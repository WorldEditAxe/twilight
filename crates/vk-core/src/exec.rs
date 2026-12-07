//! Translation of recorded Vulkan commands into WebGPU work, at submit time.
//!
//! [`Exec`] walks the [`Cmd`] list with a model of the Vulkan state (bound pipelines and sets, dynamic state,
//! vertex and index buffers, the current render pass) and writes the corresponding commands to the device's
//! [`CommandStream`]. State is applied lazily at draws and dispatches, and only when it differs from what the open
//! WebGPU pass already has.

use std::collections::HashMap;
use std::sync::Arc;

use gpu::{
    buffer_usage, BufferCopy, BufferId, ColorAttachment, Command, CommandStream, DepthStencilAttachment, Extent3d, FormatKind,
    IndexFormat, LoadOp, Origin3d, PassStart, QuerySetId, ReadSource, RenderPassDesc, TextureAspect, TextureCopy, TextureFormat,
};
use vk_types::*;

use crate::command::{Cmd, DynCmd, Recorded};
use crate::depthrange::Range;
use crate::depthwrite;
use crate::descriptor::{bind_group, dynamic_offsets, state_buffer_bytes, DescriptorSet, EntryKind, GroupEntry, GroupSpec};
use crate::device::Device;
use crate::formats;
use crate::packedwrite;
use crate::pipeline::{split_constants, ConstPass, Kind, Pipeline, StencilValues, TargetBlend, VariantKey};
use crate::query::{QueryPool, RESOLVE_STRIDE, STAT_BITS, STAT_FRAGMENT};
use crate::renderpass::{AttRef, Framebuffer, RenderPass};
use crate::resource::{Buffer, Image, ImageView, Sampler};
use crate::sampler_state;
use crate::transfer;
use crate::util::{align_up, diag, lock};
use vk_shader::{PUSH_CONSTANT_BYTES, SAMPLER_STATE_BYTES, STATE_BYTES, Y_FLIP_OFFSET};

mod bda;
mod exact;
mod bindless;
mod compressed;
mod indirect;
mod coopvec;
mod depth_copies;
mod depth_parts;
mod draw_state;
mod fit;
mod stencil_export;
mod stencil_writes;
mod tensor;
mod datagraph;
mod memdecomp;
mod native_ms;
mod peers;
mod residency;
mod pulled;
mod geometry;
mod round_depth;
mod gpu_list;
mod mesh;
mod heap;
mod restart;
mod view_areas;
mod inherit;
mod single;
mod slab;
mod sparse;
mod stamps;
mod tess;
mod template;
pub use template::TemplateStore;
pub(crate) mod times;
mod xfb;
use datagraph::bind_index;
use mesh::MeshBatch;
use pulled::PulledRun;
use restart::RestartList;
use tess::TessArgs;

/// The time the shader clock (`VK_KHR_shader_clock`) of a draw or dispatch starts from: nanoseconds since the first one asked,
/// from a second on so that no clock is zero.
fn shader_clock() -> u64 {
    static START: std::sync::OnceLock<crate::clock::Instant> = std::sync::OnceLock::new();
    1_000_000_000 + START.get_or_init(crate::clock::Instant::now).elapsed().as_nanos() as u64
}

/// Usages of a buffer in a WebGPU usage scope. A scope with the writable one and any other one is invalid.
const USE_UNIFORM: u8 = 1;
const USE_STORAGE_READ: u8 = 2;
const USE_STORAGE_WRITE: u8 = 4;

/// Bytes of the arena reserved for one push constant / state slot (a multiple of the storage offset alignment).
pub const STATE_SLOT: u64 = 256;

#[derive(Clone)]
struct BoundSet {
    set: Arc<DescriptorSet>,
    dynamic: Vec<u32>,
}

/// The bind group a group of a pipeline was last given for its descriptor sets (`Exec::bind_groups`): the next draw whose sets
/// are the same ones, unchanged and bound with the same dynamic offsets, takes it as it is.
struct GroupMemo {
    /// The group's spec (its address in its pipeline) and layout.
    spec: usize,
    layout_id: u64,
    state: BufferId,
    /// Each member set: its address, id, version and dynamic offsets.
    sets: Vec<(usize, u64, u64, Vec<u32>)>,
    group: gpu::BindGroupId,
    /// The dynamic offsets of the group's descriptors (the state slot's comes after them).
    offsets: Vec<u32>,
}

/// What a draw needs of the draw before it when only push constants and the draw's own parameters changed since
/// (`Exec::draw_once_stages`): its render state is still the open pass's, the state record (push constants, draw
/// parameters) is made again and bound at its offset in the group that holds it.
#[derive(Clone)]
struct Repeat {
    /// The pipeline as the draw drew with it (the bound one, then its variants for the bound descriptors).
    pipe: Arc<Pipeline>,
    bound: usize,
    indexed: bool,
    /// The stage reads the draw's parameters (first vertex / instance, draw index).
    params: bool,
    /// The pass and its command count after the draw: nothing was recorded into it since.
    stamp: (u64, u64),
    xf: ViewportXform,
    /// The group holding the state record: its index, bind group, the other dynamic offsets and the state buffer.
    group: u32,
    bind_group: gpu::BindGroupId,
    offsets: Vec<u32>,
    state_buf: BufferId,
    /// The group holds a draw block too (its offset comes before the record's).
    draw: bool,
}

impl BoundSet {
    /// The dynamic offset the set was bound with for the descriptor `(binding, element)` (0 for a static one).
    fn dynamic_offset(&self, binding: u32, element: u32) -> u64 {
        self.set.layout.dynamic_index(binding, element).and_then(|i| self.dynamic.get(i)).copied().unwrap_or(0) as u64
    }
}

/// Where a set bound with `vkCmdSetDescriptorBufferOffsetsEXT` reads its descriptors: the layout, the descriptor buffer binding and the
/// offset in the buffer there.
#[derive(Clone)]
struct DescriptorBufferSet {
    layout: Arc<crate::descriptor::DescriptorSetLayout>,
    index: u32,
    offset: u64,
}

struct ActiveRp {
    rp: Arc<RenderPass>,
    fb: Arc<Framebuffer>,
    views: Vec<Arc<ImageView>>,
    clears: Vec<VkClearValue>,
    subpass: usize,
    /// First pass of the subpass was started with the attachments' own load ops (later ones resume with `Load`).
    started: bool,
    /// The layer of the attachments the open WebGPU pass renders to (a layered framebuffer is drawn layer by layer).
    layer: u32,
    /// The sample of the multisampled attachments the open WebGPU pass renders to (a multisampled image is a texture of a
    /// layer for each sample: the draws are made sample by sample, see [`crate::resource::Image::sample_layer`]).
    sample: u32,
    /// The group of color targets the open WebGPU pass renders to (a subpass with more color attachments than a pass has
    /// targets is drawn group by group, see [`crate::pipeline::target_width`]).
    group: u32,
    /// The render area: the part of the attachments the pass loads, clears, renders to and resolves.
    area: VkRect2D,
    /// The render area of each view of a multiview pass, where the application gave them (`VK_QCOM_multiview_per_view_render_areas`;
    /// empty: `area` is every view's).
    view_areas: Vec<VkRect2D>,
    /// The fragment output location of each color attachment (`vkCmdSetRenderingAttachmentLocations`; empty: the
    /// identity). The pass's color targets are laid out by location, as the pipelines' are.
    locations: Vec<u32>,
    /// The single-sampled attachments of the active subpass that it renders with several samples
    /// (`VkMultisampledRenderToSingleSampledInfoEXT`), see [`Exec::enter_single`].
    single: Vec<Single>,
    /// The attachments of the active subpass that are larger than the smallest one it renders to, see [`Exec::enter_fit`].
    fits: Vec<Fit>,
    /// The offsets of the fragment density map the subpass is shaded with, by layer (`VK_EXT_fragment_density_map_offset`; none:
    /// the map is where it is).
    density_offsets: Vec<VkOffset2D>,
    /// The attachments of the active subpass that it renders to in their natively multisampled stand-ins (see [`crate::native_ms`];
    /// empty: the subpass draws sample by sample).
    native: Vec<native_ms::NativeAtt>,
}

/// A single-sampled attachment of a multisampled-render-to-single-sampled subpass: the subpass renders to `ms`, an image of
/// the emulation's own with the samples of the subpass, and resolves it into `orig` when it ends.
struct Single {
    idx: usize,
    orig: Arc<ImageView>,
    ms: Arc<ImageView>,
}

/// An attachment of a subpass that renders to attachments of several sizes: the subpass renders to `fit`, an image of the
/// emulation's own of the smallest size, and copies it back into `orig` when it ends (WebGPU's passes need attachments of one size).
struct Fit {
    idx: usize,
    orig: Arc<ImageView>,
    fit: Arc<ImageView>,
}

impl ActiveRp {
    /// The render area of the view `view`.
    fn area_of(&self, view: u32) -> VkRect2D {
        self.view_areas.get(view as usize).copied().unwrap_or(self.area)
    }

    /// Whether the render area of the view `view` leaves out part of the `w` x `h` attachments (WebGPU's passes always clear,
    /// store and resolve them whole).
    fn area_is_partial(&self, view: u32, w: u32, h: u32) -> bool {
        let a = self.area_of(view);
        a.offset.x > 0 || a.offset.y > 0 || a.extent.width < w || a.extent.height < h
    }
}

/// The part of a `w` x `h` attachment that the render area `area` (none: the whole) covers: its offset and its size.
fn clip_to_area(area: Option<VkRect2D>, w: u32, h: u32) -> ((i32, i32), (u32, u32)) {
    let at = area.map_or((0, 0), |r| (r.offset.x.max(0), r.offset.y.max(0)));
    match area {
        Some(r) => (at, (r.extent.width.min(w.saturating_sub(at.0 as u32)), r.extent.height.min(h.saturating_sub(at.1 as u32)))),
        None => (at, (w, h)),
    }
}

/// How a draw is cut into draws of their own (`Exec::serial_cut`).
#[derive(Clone, Copy, Debug)]
enum Cut {
    /// One draw for each instance.
    Instances,
    /// One draw for each primitive of each instance: `per` vertices, `step` vertices from one to the next; the odd primitives of a strip
    /// are drawn with the winding flipped.
    Primitives { per: u32, step: u32, flips: bool },
}

#[derive(Default, Clone)]
struct Applied {
    pipeline: Option<gpu::RenderPipelineId>,
    viewport: Option<[f32; 6]>,
    scissor: Option<[u32; 4]>,
    groups: Vec<Option<(gpu::BindGroupId, Vec<u32>)>>,
    vbufs: Vec<Option<(BufferId, u64)>>,
    index: Option<(BufferId, IndexFormat, u64)>,
    // (`None`: not known, a pass that continues an earlier one, or the clear draws of a pass, leave their own: the next draw sets them.)
    blend: Option<[f32; 4]>,
    stencil_ref: Option<u32>,
}

impl Applied {
    /// Notes group `index` bound as `group` with the dynamic offsets `base` then `extra` (those of the draw block and the state
    /// record, of a group that holds them): `None` when it is bound so already, else the offsets to bind it with (the vector the
    /// group had keeps its room).
    fn bind_group(&mut self, index: u32, group: gpu::BindGroupId, base: &[u32], extra: &[u32]) -> Option<Vec<u32>> {
        let i = index as usize;
        if self.groups.len() <= i {
            self.groups.resize(i + 1, None);
        }
        let n = base.len() + extra.len();
        let same = self.groups[i].as_ref().is_some_and(|(g, o)| *g == group && o.len() == n && o[..base.len()] == *base && o[base.len()..] == *extra);
        if same {
            return None;
        }
        let mut offsets = Vec::with_capacity(n);
        offsets.extend_from_slice(base);
        offsets.extend_from_slice(extra);
        match &mut self.groups[i] {
            Some((g, o)) => {
                *g = group;
                o.clear();
                o.extend_from_slice(&offsets);
            }
            slot => *slot = Some((group, offsets.clone())),
        }
        Some(offsets)
    }
}

struct Slot {
    buffer: BufferId,
    offset: u64,
    data: Vec<u8>,
    /// The submission of the stream it was written for (`CommandStream::submissions`): the arena's bytes are another
    /// submission's after a flush.
    serial: u64,
    /// A state record: the template record it was placed for, which it equals (a replay of the template finds it by this
    /// without comparing the bytes; the record is kept alive by it, so its address names no other).
    origin: Option<Arc<[u8]>>,
    /// A draw block: `Exec::push_epoch` when it was made (the push constants are the same while it is).
    epoch: u64,
}

/// The state records written lately besides the last one ([`Exec::place_state`] finds a draw's among them), at most this many.
const RECENT_RECORDS: usize = 32;

/// The draw parameters as the draw block holds them (little-endian words).
fn bytemuck_params(p: [u32; 3]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for (i, w) in p.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// The values extended dynamic state commands set (`None`: not set yet, the pipeline's own apply).
#[derive(Default, Clone)]
struct DynamicState {
    cull: Option<VkCullModeFlags>,
    front_ccw: Option<bool>,
    /// The front face a generated state flags token set (it wins over the pipeline's and the dynamic one).
    indirect_front_ccw: Option<bool>,
    topology: Option<VkPrimitiveTopology>,
    depth_test: Option<bool>,
    depth_write: Option<bool>,
    depth_compare: Option<VkCompareOp>,
    stencil_test: Option<bool>,
    stencil_ops: [Option<gpu::StencilFaceState>; 2],
    discard: Option<bool>,
    restart: Option<bool>,
    /// The index that restarts primitives (`VK_EXT_primitive_restart_index`); the largest index of the type until set.
    restart_index: Option<u32>,
    bias_enable: Option<bool>,
    // Extended dynamic state 3 and the other EXT dynamic states.
    logic_op: Option<VkLogicOp>,
    logic_enable: Option<bool>,
    depth_clamp: Option<bool>,
    depth_clip: Option<bool>,
    polygon: Option<VkPolygonMode>,
    samples: Option<u32>,
    sample_mask: Option<u64>,
    alpha_to_coverage: Option<bool>,
    alpha_to_one: Option<bool>,
    coverage_to_color: Option<bool>,
    coverage_location: Option<u32>,
    blend_enable: Vec<Option<bool>>,
    blend_eq: Vec<Option<VkColorBlendEquationEXT>>,
    write_mask: Vec<Option<u32>>,
    write_enable: Vec<bool>,
    provoking: Option<VkProvokingVertexModeEXT>,
    raster_stream: Option<u32>,
    conservative: Option<VkConservativeRasterizationModeEXT>,
    overestimation: Option<f32>,
    sample_locations_enable: Option<bool>,
    sample_locations: Option<crate::gfxstate::SampleLocations>,
    blend_advanced: Vec<Option<VkColorBlendAdvancedEXT>>,
    line_mode: Option<VkLineRasterizationMode>,
    stipple_enable: Option<bool>,
    clip_neg_one: Option<bool>,
    clamp_range: Option<Option<(f32, f32)>>,
    bounds: Option<(f32, f32)>,
    bounds_enable: Option<bool>,
    discard_rects: Vec<Option<VkRect2D>>,
    discard_enable: Option<bool>,
    discard_mode: Option<VkDiscardRectangleModeEXT>,
    viewport_swizzles: Vec<Option<u32>>,
    w_scalings: Vec<Option<(f32, f32)>>,
    w_scaling_enable: Option<bool>,
    exclusive_scissors: Vec<Option<VkRect2D>>,
    exclusive_enables: Vec<Option<bool>>,
    fragment_rate: Option<crate::fsr::Rate>,
    vertex_input: Option<crate::gfxstate::VertexInput>,
    /// Counts the `vkCmdSetVertexInputEXT` calls (invalidates `Exec::vl_cache`).
    vi_serial: u64,
}

/// The state buffer's `y_flip` and the transform from a viewport to the part of it WebGPU can draw to.
#[derive(Clone, Copy, Debug)]
struct ViewportXform {
    y_flip: f32,
    scale: [f32; 2],
    bias: [f32; 2],
    /// The viewport's size in pixels (what a point's size and a line's width are measured against).
    size: [f32; 2],
}

impl Default for ViewportXform {
    fn default() -> Self {
        ViewportXform { y_flip: -1.0, scale: [1.0, 1.0], bias: [0.0, 0.0], size: [1.0, 1.0] }
    }
}

impl ViewportXform {
    /// `viewport` and `clipped` are `[x, y, width, height]` in framebuffer coordinates, `clipped` inside `viewport`.
    /// `shift` is how far (in pixels, down and right) the geometry is moved: a multisampled image is drawn sample by sample, and
    /// a sample is where the pixel centers of its layer are after the move.
    fn new(y_flip: f32, viewport: [f32; 4], clipped: [f32; 4], shift: (f32, f32)) -> ViewportXform {
        let [wx, wy, ww, wh] = viewport;
        let [cx, cy, cw, ch] = clipped;
        let (sx, sy) = (ww / cw, wh / ch);
        ViewportXform {
            y_flip,
            scale: [sx, sy],
            bias: [sx - 1.0 + 2.0 * (wx - cx) / cw + 2.0 * shift.0 / cw, 1.0 - sy - 2.0 * (wy - cy) / ch - 2.0 * shift.1 / ch],
            size: [ww, wh],
        }
    }
}

/// Stores `items` at `first..` of `v`.
fn put_range<T: Copy + Default>(v: &mut Vec<T>, first: u32, items: &[T]) {
    let end = first as usize + items.len();
    if v.len() < end {
        v.resize(end, T::default());
    }
    v[first as usize..end].copy_from_slice(items);
}

fn put_from<T: Clone>(v: &mut Vec<Option<T>>, first: u32, values: impl Iterator<Item = T>) {
    for (i, x) in values.enumerate() {
        let at = first as usize + i;
        if v.len() <= at {
            v.resize(at + 1, None);
        }
        v[at] = Some(x);
    }
}

/// The peers of one group that a draw or dispatch wrote, with the texels the group had before it (a buffer laid out by
/// [`peer_levels`]).
struct PeerMerge {
    images: Vec<Arc<Image>>,
    base: BufferId,
    bytes: u64,
}

/// One mip level of an image in the buffer its whole-image copies go through.
struct PeerLevel {
    mip: u32,
    offset: u64,
    row_bytes: u32,
    size: Extent3d,
}

/// Where every level of `img` lies in a buffer (rows padded to 256 bytes) and how many bytes (a multiple of 256) it takes.
fn peer_levels(img: &Image) -> (Vec<PeerLevel>, u64) {
    let three = img.image_type == VK_IMAGE_TYPE_3D;
    let mut levels = Vec::new();
    let mut at = 0u64;
    for mip in 0..img.mip_levels {
        let (w, h, d) = img.mip_extent(mip);
        let row_bytes = align_up(w as u64 * img.info.texel_bytes as u64, 256) as u32;
        let slices = if three { d } else { img.array_layers };
        levels.push(PeerLevel { mip, offset: at, row_bytes, size: Extent3d { width: w, height: h, depth_or_array_layers: slices } });
        at += align_up(row_bytes as u64 * h as u64 * slices as u64, 256);
    }
    (levels, at)
}

/// The state a submission leaves in its queue, which the next one starts from when the device has `commandBufferInheritance`
/// (`VK_NV_command_buffer_inheritance`): what was bound and set, but for the render pass and the queries.
#[derive(Clone)]
pub struct Inherited {
    gfx: Option<Arc<Pipeline>>,
    compute: Option<Arc<Pipeline>>,
    shaders: [Option<Arc<crate::shader_object::ShaderObject>>; crate::shader_object::SLOTS],
    gfx_shaders: bool,
    sets: [Vec<Option<BoundSet>>; 3],
    desc_buffers: Vec<Option<(Arc<Buffer>, u64)>>,
    desc_sets: [Vec<Option<DescriptorBufferSet>>; 3],
    heap_resource: Option<crate::heap::HeapBind>,
    heap_sampler: Option<crate::heap::HeapBind>,
    push: [u8; PUSH_CONSTANT_BYTES as usize],
    /// The push constant banks after the first (`VK_NV_push_constant_bank`), bank 1 first; the ones nothing pushed to are not here.
    push_banks: Vec<[u8; PUSH_CONSTANT_BYTES as usize]>,
    viewports: Vec<VkViewport>,
    scissors: Vec<VkRect2D>,
    /// How many of the viewports count: the last `vkCmdSetViewportWithCount`'s, or the most any command set.
    viewport_count: usize,
    blend: [f32; 4],
    stencil: [StencilValues; 2],
    bias: (f32, f32, f32),
    bias_representation: Option<crate::formats::BiasRepr>,
    line_width: f32,
    line_stipple: (u32, u16),
    dynamic: DynamicState,
    vbufs: Vec<Option<(Arc<Buffer>, u64)>>,
    vstrides: Vec<u32>,
    vsizes: Vec<u64>,
    index: Option<(Arc<Buffer>, u64, VkIndexType)>,
    null_index: Option<VkIndexType>,
    index_size: u64,
    patch_points: u32,
    domain_upper_left: bool,
}

pub struct Exec<'a> {
    dev: &'a Arc<Device>,
    stream: &'a mut CommandStream,
    gfx: Option<Arc<Pipeline>>,
    compute: Option<Arc<Pipeline>>,
    /// The bound shader objects by stage (see [`crate::shader_object::slot_of`]).
    shaders: [Option<Arc<crate::shader_object::ShaderObject>>; crate::shader_object::SLOTS],
    /// The graphics stages come from shader objects: `gfx` is made from them for the draw's attachments.
    gfx_shaders: bool,
    sets: [Vec<Option<BoundSet>>; 3],
    /// The descriptor buffers bound (`vkCmdBindDescriptorBuffersEXT`), by binding.
    desc_buffers: Vec<Option<(Arc<Buffer>, u64)>>,
    /// The sets that read their descriptors from them, per bind point and set number: `resolve_descriptor_buffers` decodes them into
    /// `sets` ahead of a draw or a dispatch.
    desc_sets: [Vec<Option<DescriptorBufferSet>>; 3],
    desc_cache: crate::descbuf::Cache,
    /// The descriptor heaps bound (`vkCmdBindResourceHeapEXT`, `vkCmdBindSamplerHeapEXT`) and the sets that pipelines for heaps read from them.
    heap_resource: Option<crate::heap::HeapBind>,
    heap_sampler: Option<crate::heap::HeapBind>,
    heap_sets: HashMap<u64, heap::HeapSet>,
    /// The texel buffer views a heap set let go of when its descriptors changed: their mirrors are in commands the stream has not run yet.
    heap_retired: Vec<crate::descriptor::Descriptor>,
    push: [u8; PUSH_CONSTANT_BYTES as usize],
    push_banks: Vec<[u8; PUSH_CONSTANT_BYTES as usize]>,
    viewports: Vec<VkViewport>,
    scissors: Vec<VkRect2D>,
    viewport_count: usize,
    /// The layer and the viewport index the draw being recorded renders to (the state buffer's `layer` and `viewport`).
    target: [i32; 2],
    blend: [f32; 4],
    /// The dynamic stencil values of the front and back face.
    stencil: [StencilValues; 2],
    bias: (f32, f32, f32),
    /// The representation `vkCmdSetDepthBias2EXT` gave the dynamic bias constant.
    bias_representation: Option<crate::formats::BiasRepr>,
    /// The constant depth bias the vertex stage of the draw being recorded adds (see [`vk_shader::DEPTH_BIAS_OFFSET`]), the
    /// clamp it has, and the factor from the depth range of the viewport the draw renders to.
    draw_shader_bias: crate::formats::ShaderBias,
    draw_bias_clamp: f32,
    /// The constant bias the hardware adds (a count of its steps, for a draw whose bias the vertex stage does not add).
    draw_bias_count: f32,
    draw_depth_scale: f32,
    /// The draw's depth is neither clipped nor clamped (`VK_EXT_depth_clamp_zero_one`): the vertex stage maps it into the depth
    /// range of the viewport, which WebGPU is given as 0 to 1, with this first depth of the range (`draw_depth_scale` is its size).
    draw_depth_remap: Option<f32>,
    /// With a remap, the fragment stage maps the depth for each fragment instead (a depth range beyond 0 to 1 that a fixed-point depth
    /// attachment is given, with the depth clipped instead of clamped): the vertex stage keeps the depth the shader wrote, which the
    /// hardware clips by, and the fragment module of the draw (`VariantKey::depth_map`) maps what it interpolated.
    draw_depth_mapped: bool,
    /// `vk_shader::SOFT_OFFSET`, of a draw whose depth the fragment stage clips and clamps; `None` when the hardware does.
    draw_soft_depth: Option<[f32; 8]>,
    /// The table of the images the draw reads by hand (see `crate::bindless`).
    bound_table: Option<bindless::BoundTable>,
    /// The storage images of the very long arrays, as the arena will hold them for the draw (see `crate::bindless`).
    bindless_image_places: Vec<((u64, u32, u32, u32), u64, Arc<ImageView>)>,
    /// Where the arena holds the inline uniform blocks of the draw, and their bytes, by set and binding.
    bda_inline: HashMap<(u32, u32), (u64, u64)>,
    /// ... and as it holds them: the image, level, layer, layers, where they are and their row pitch.
    bindless_image_pitches: Vec<(u64, u32, u32, u32, u64, u32)>,
    /// With a remap, the factor from the depth of the viewport to the one WebGPU stores (the reciprocal of its clamp range).
    draw_bias_scale: f32,
    /// The lowest depth and the inverse of the width of the range the draw's depth attachment stores its depths in, when it is ranged
    /// (see [`vk_shader::DEPTH_STORE_OFFSET`]).
    draw_depth_store: (f32, f32),
    /// The draw's clip volume has depths from -w to w (`VK_EXT_depth_clip_control`): the vertex stage maps them to 0 to w.
    draw_neg_one: bool,
    /// The width set by `vkCmdSetLineWidth`, and the width of the lines the draw being recorded makes.
    line_width: f32,
    draw_line_width: f32,
    /// The fragment flags of the next draw's state buffer (`vk_shader::FRAGMENT_*`).
    draw_fragment_flags: u32,
    /// The discard rectangle test of the next draw (the block of the state buffer at `vk_shader::DISCARD_OFFSET`).
    draw_discard: [u32; vk_shader::DISCARD_WORDS as usize],
    /// The viewport swizzle and W scaling of the next draw's viewport (the block of the state buffer at `vk_shader::NV_OFFSET`).
    draw_nv: [u32; vk_shader::NV_WORDS as usize],
    /// The fragment shading rate of the next draw (the block of the state buffer at `vk_shader::FSR_OFFSET`).
    draw_fsr: [u32; vk_shader::FSR_WORDS as usize],
    /// The fragment density map of the next draw (the block at `vk_shader::FDM_OFFSET`).
    draw_fdm: [u32; vk_shader::FDM_WORDS as usize],
    /// What the draw does with the destination of the attachments it reads (the block of the state buffer at `vk_shader::DST_OFFSET`,
    /// see `Exec::snapshot_dst`), and the copies it reads them from (keyed by the `DstEntry`s of the state group).
    draw_dst: [u32; vk_shader::DST_WORDS as usize],
    /// The early fragment tests of the draw (the words from `vk_shader::DST_EARLY_WORD`: see `Exec::early_words`), put in `draw_dst`.
    draw_early: [u32; 3],
    dst_views: gpu::FxHashMap<(u32, u32, u32), gpu::TextureViewId>,
    /// The copies of the attachments the fragment shader reads as tile images, taken once for the draw of a layer and bound in every
    /// pass of it (keyed like `dst_views`, which they are added to: see `Exec::snapshot_tiles`).
    tile_views: gpu::FxHashMap<(u32, u32, u32), gpu::TextureViewId>,
    /// The draw in hand is the odd primitive of a strip cut into primitives: it is made with the front face flipped.
    flip_winding: bool,
    /// The position within the pixel of the sample the draw in hand is made for.
    draw_sample_position: (f32, f32),
    /// The first workgroup and the workgroups of the dispatch in hand when it was shifted or split (see
    /// [`vk_shader::DISPATCH_BASE_OFFSET`]); zero for everything else.
    dispatch_base: [u32; 3],
    dispatch_groups: [u32; 3],
    /// The factor and pattern `vkCmdSetLineStipple` set, and the stipple words (see [`vk_shader::LINE_STIPPLE_OFFSET`]) of the
    /// draw being recorded.
    line_stipple: (u32, u16),
    draw_line_stipple: [u32; 2],
    /// The conservative rasterization of the next draw (the block of the state buffer at `vk_shader::CONSERVATIVE_OFFSET`).
    draw_conservative: [f32; vk_shader::CONSERVATIVE_WORDS as usize],
    /// The block of the state buffer at `vk_shader::MS_OFFSET` for the pass being drawn (zeros: every sample is shaded).
    draw_ms: [u32; vk_shader::MS_WORDS as usize],
    /// Extended dynamic state, as last set.
    dynamic: DynamicState,
    /// The vertex layout made from the dynamic vertex input for a pipeline: `(vertex input serial, pipeline id, layout)`.
    vl_cache: Option<(u64, u64, Arc<crate::pipeline::VertexLayout>)>,
    vbufs: Vec<Option<(Arc<Buffer>, u64)>>,
    /// The strides given by `vkCmdBindVertexBuffers2`, by Vulkan binding.
    vstrides: Vec<u32>,
    /// The sizes of the bound ranges (`VK_WHOLE_SIZE`: to the end of the buffer), by Vulkan binding.
    vsizes: Vec<u64>,
    /// `[first_vertex, vertex_count, first_instance, instance_count]` of the direct draw being prepared.
    vrange: Option<[u32; 4]>,
    /// The parameters of the draw being prepared, for a tessellated pipeline (which pulls its vertices itself).
    tess_args: Option<TessArgs>,
    /// Set by the passes of a draw whose intermediate storage (vertex records, control points, ...) is more than a buffer binding
    /// holds: the instances of the draw that fit, and the vertices of one instance that fit when no whole instance does. The draw
    /// draws nothing, and is made again as draws that fit (`Exec::draw_cut`).
    instance_room: Option<(u32, u32)>,
    /// The draws in hand are the pieces of a draw the passes found too big (`Exec::draw_cut`): its input was counted into the
    /// statistics queries already, when it was found so (`Exec::count_input`).
    inputs_counted: bool,
    /// The number of the first primitive of the draw in hand within its instance: a piece of a draw cut into runs of its
    /// primitives (`Exec::draw_cut`) numbers them (`gl_PrimitiveID`, `gl_PrimitiveIDIn`) on from the draw's own.
    prim_base: u32,
    /// The list the draw in hand is made of, instead of its indices: a piece of a draw cut into runs of the primitives of its
    /// list (`Exec::draw_cut`: a fan, or indices that restart).
    forced_list: Option<RestartList>,
    /// The list the GPU works out for the draws a draw was cut into (`Exec::draw_cut`), between the cut and the draws.
    gpu_list: Option<gpu_list::GpuList>,
    /// The piece of a mesh launch being drawn, and the piece after it when its passes found the launch is larger.
    mesh_batch: Option<MeshBatch>,
    mesh_next: Option<MeshBatch>,
    /// The list that the indexed draw being prepared is made of, when primitive restart rewrote its indices.
    restart_list: Option<RestartList>,
    /// The buffer that holds the vertices of every binding of the draw being made when the pulled vertex stage reads
    /// more bindings than it has buffers for, and where each binding starts in it (see `Exec::gather_vertex_buffers`).
    merged_vertices: Option<(BufferId, HashMap<u32, (u64, u64)>)>,
    /// The input patch size of `vkCmdSetPatchControlPointsEXT`.
    patch_points: u32,
    /// The draw index set for the next draw (a multi-draw's), then the `[base vertex, base instance, draw index]` of
    /// the draw being prepared, which the state buffer's header carries to the shader.
    draw_id: u32,
    /// The one view of a multiview subpass the draw in progress renders (a draw whose pre-rasterization stages read the
    /// view index runs them, and renders, once per view).
    view_only: Option<u32>,
    draw_params: [u32; 3],
    /// The domain origin of `vkCmdSetTessellationDomainOriginEXT` (true: upper left, the default).
    domain_upper_left: bool,
    /// Storage texel buffers a shader may have written since their mirror was last copied back.
    texel_pending: Vec<Arc<crate::bufview::BufferView>>,
    /// The storage images a draw or dispatch uses with atomics, as buffers, until their words are copied back.
    image_pending: Vec<crate::resource::ImageMirror>,
    /// The word of its pool that the mirror of each element of the arrays of storage images that share a buffer starts at, for the
    /// draw or dispatch being made (an element with no part is not here: see [`Exec::mirror_pool`]).
    pool_bases: HashMap<(u32, u32, u32), u32>,
    /// The images with peers that a draw or a dispatch wrote (see [`Exec::sync_peers`]).
    alias_pending: Vec<Arc<Image>>,
    /// The tensors that alias an image and that a shader wrote: the image's packed buffer takes their bytes (see [`Exec::sync_tensor_links`]).
    tensor_pending: Vec<Arc<crate::tensor::Tensor>>,
    /// The block-compressed images whose raw images the GPU wrote in this execution (their blocks take the texels at the end).
    block_pending: Vec<Arc<Image>>,
    /// The peers of one group that the same draw or dispatch wrote, with the texels they had before it.
    peer_merges: Vec<PeerMerge>,
    /// The stand-ins of ranges of buffers of several WebGPU buffers that shaders may write: the stand-in, the buffer, the offset and the size.
    segment_writes: Vec<(Arc<Buffer>, Arc<Buffer>, u64, u64)>,
    /// The views of stand-ins of several parts of an image that shaders may write (see `Exec::sync_part_views`).
    part_views: Vec<Arc<ImageView>>,
    /// The attachments of the pass that are such stand-ins.
    /// The copies of storage images another view of them writes too: the texels as they were, the view's, and the copy they go into, and its words.
    mirror_merges: Vec<(BufferId, BufferId, BufferId, u64)>,
    /// The views of aliases that store beside such a copy: the view, the copy as it was, the copy, its bytes, its pitch and its size.
    mirror_alias_merges: Vec<(Arc<ImageView>, BufferId, BufferId, u64, u32, Extent3d)>,
    /// The attachments of the render pass that have peers: they are the writers when it ends.
    alias_rp: Vec<Arc<Image>>,
    /// The buffers with a device address that a draw or dispatch has in the address arena, until they are copied back.
    bda_pending: bda::Pending,
    /// ... and the draw or dispatch may have written them.
    bda_writes: bool,
    /// The buffers without an address that a pipeline reads through the arena anyway (`Exec::stage_buffers`): their ids, and the arena
    /// offsets their copies start at, until the copies are written back.
    bda_staged: HashMap<u64, u64>,
    /// The arena copy holds none of the buffers with an address: the copies of the others start at its first byte (see
    /// [`Exec::arena_base`]).
    bda_bare: bool,
    /// A draw or dispatch ran shaders that can abort (the device may be lost when the submission is done).
    abort_possible: bool,
    index: Option<(Arc<Buffer>, u64, VkIndexType)>,
    /// The index type of a null index buffer (`nullDescriptor`, maintenance6): every index it supplies reads zero.
    null_index: Option<VkIndexType>,
    /// The bytes of the bound index range (`VK_WHOLE_SIZE`: to the end of the buffer).
    index_size: u64,
    /// A conditional rendering block is active and its condition says to discard what it affects.
    cond_skip: bool,
    /// The conditional rendering block that is active: the gate its commands run under (the condition is computed on the GPU
    /// into the gate's predicate, see `begin_conditional`).
    cond: Option<gpu::Gate>,
    /// The buffers bound for transform feedback, and the capture in progress.
    xfb_bound: Vec<Option<xfb::XfbBinding>>,
    /// The bindings a capture writes to copies of (see `begin_xfb`): the binding, the copy, where in it the range starts, and its bytes.
    xfb_split: Vec<(usize, xfb::XfbBinding, Arc<Buffer>, u64, u64)>,
    xfb: Option<xfb::XfbActive>,
    /// The queries counting primitives that have begun.
    host_queries: Vec<xfb::HostQuery>,
    /// The statistics query that counts fragment shader invocations and has begun: an occlusion query in each pass it spans.
    stats_fragments: Option<(Arc<QueryPool>, u32)>,
    /// The commands run so far by kind, and the performance queries (`VK_KHR_performance_query`) that have begun.
    perf: crate::perf_query::Counts,
    perf_queries: Vec<crate::perf_query::Running>,
    /// The pools whose GPU timestamps the submission writes: they read them back once it is submitted.
    timestamp_pools: Vec<Arc<QueryPool>>,
    /// Buffers of the passes that outlive a submission made in the middle of a draw (released at the end).
    kept: Vec<BufferId>,
    rp: Option<ActiveRp>,
    applied: Applied,
    slot: Option<Slot>,
    epilogue: Vec<Command>,
    /// The occlusion query pool the passes of the active subpass carry (the pool of its first `vkCmdBeginQuery`).
    pass_query_set: Option<QuerySetId>,
    /// The occlusion query that has begun and not ended: a pass that resumes it begins a slot of its own.
    open_query: Option<(Arc<QueryPool>, u32)>,
    /// The precise occlusion query counted exactly that has begun and not ended (see `crate::exact_count`).
    exact_occ: Option<exact::ExactOcc>,
    /// The buffers the open render pass used so far, by id (WebGPU checks usages per pass): [`USE_UNIFORM`] and the
    /// others, and the pass serial they belong to.
    scope: HashMap<u64, u8>,
    scope_serial: u64,
    /// Read-only buffer bindings of the draw or dispatch being prepared that are served from copies, by
    /// `(set, binding, element)`: the copy and its size.
    snapshots: gpu::FxHashMap<(u32, u32, u32), (BufferId, u64)>,
    /// Written storage bindings of the draw or dispatch being prepared that are served from larger copies (the buffer is smaller than the
    /// shader's block type) or from a part of a pool (see [`Exec::mirror_texel_pool`]): the copy, where the bytes start in it, the buffer
    /// and the range of it that comes back from the copy when the dispatch is done.
    writebacks: Vec<(BufferId, u64, Arc<Buffer>, u64, u64)>,
    /// Copies of the images a draw samples and also renders to, by `(set, binding, element)` (see `plan_image_feedback`).
    view_snapshots: gpu::FxHashMap<(u32, u32, u32), gpu::TextureViewId>,
    /// The bind groups made for the commands recorded so far from buffers and views of their own (see [`crate::descriptor::ScopedGroups`]).
    scoped_groups: crate::descriptor::ScopedGroups,
    /// The last bind group of each `(bind point, group)` (see [`GroupMemo`]); cleared by a submission in parts, which may
    /// release the groups the device's cache let go of.
    group_memo: gpu::FxHashMap<(usize, u32), GroupMemo>,
    /// The draw a next one may repeat (see [`Repeat`]); any command but a draw and push constants drops it.
    repeat: Option<Repeat>,
    /// What was bound in the passes the stream set aside for other targets of the subpass, by target (see `Exec::set_target`).
    lane_applied: Vec<((u32, u32, u32), Applied)>,
    /// The passes `resume_pass` began, by target, with the serial of the state they were made in (`template::Templates::serial`).
    resume_descs: Vec<(u64, (u32, u32, u32), RenderPassDesc)>,
    /// How the last `resume_pass` began its pass.
    resumed: Option<PassStart>,
    /// The draw templates and their state epoch (see [`template`]).
    templates: template::Templates,
    /// The state record the last `bind_groups` bound (buffer, offset).
    last_state: (BufferId, u64),
    /// The bytes of a state slot that is no longer the last one, to make the next in.
    state_spare: Vec<u8>,
    /// The state records written before the last one in this submission (draws that take turns with a few pipelines find
    /// theirs: see [`Exec::place_state`]).
    recent_records: Vec<Slot>,
    /// The draw block written last (see `GroupSpec::draw_bytes`), and the bytes of one that is no longer, to make the next in.
    draw_slot: Option<Slot>,
    draw_spare: Vec<u8>,
    /// Counts the changes of the push constants of bank 0 (a draw block made since none is the one to draw with again).
    push_epoch: u64,
    /// The pull plan of the draw being made ([`Exec::pull_plan`]): worked out once for the several stages of the draw that ask.
    pull_memo: std::cell::Cell<Option<Option<pulled::PullPlan>>>,
    /// The recordings of the batch this runs: what a sync of the mapped memory in the middle of it compares (all of it when not given).
    host_scope: Option<Vec<Arc<Recorded>>>,
    in_draw: bool,
    /// The draw being made fetches only inside its vertex buffers (robust vertex access needs no pulling: `Exec::prove_vertex_range`).
    vertex_in_range: bool,
    /// The input attachments of multisampled images the draw in hand reads while it renders to them, with their descriptors:
    /// each sample the draw is made for reads a copy of its own layer.
    ms_inputs: Vec<((u32, u32, u32), Arc<ImageView>, bool)>,
    /// The layer and sample the copies of `ms_inputs` of one sample were taken for, and the layer the copies of all the samples were
    /// taken for: every pass of a draw over a layer (a sample, a step of a stencil export, a group of targets) reads what the draw
    /// found, so the copies are taken before the first of them and not again after the others wrote.
    ms_snapped: Option<(u32, u32)>,
    ms_snapped_all: Option<u32>,
    /// The images the draw in hand reads back as it renders to them (`plan_image_feedback`): a float depth image among them is
    /// kept plain for the draw (not ranged: the copies it reads are of the depths, not of the range they are stored in).
    fed_back: Vec<u64>,
    /// The ranged float depth images every binding of the draw or dispatch in hand reads through a copy of their depths
    /// (`plan_depth_decodes`): they keep their range.
    decoded_depths: Vec<u64>,
    /// The uses of the draw being prepared, merged into `scope` once its pass is open.
    pending_scope: Vec<(u64, u8)>,
    /// The uses `commit_scope` merged last (what a draw template of the draw merges again).
    scope_uses: Vec<(u64, u8)>,
    /// The attachments given to passes that have none, by size (released at the end).
    dummies: std::cell::RefCell<Vec<(((u32, u32), u32), gpu::TextureId, gpu::TextureViewId)>>,
}

fn to_index_format(t: VkIndexType) -> Option<IndexFormat> {
    match t {
        VK_INDEX_TYPE_UINT16 => Some(IndexFormat::Uint16),
        VK_INDEX_TYPE_UINT32 => Some(IndexFormat::Uint32),
        _ => None,
    }
}

/// The first `N` little-endian words of `bytes`.
/// The words of a buffer range a state record counts: those that hold any of its bytes (the device reports 4 as the size
/// alignment of robust buffer accesses: a range that ends inside a word reaches the whole word, and the 8 and 16-bit
/// members of a raw block reach their last elements through it).
fn range_words(len: u64) -> u32 {
    len.div_ceil(4).min(u64::from(u32::MAX)) as u32
}

/// The bytes of a buffer range a state record holds (the field is a signed word).
fn range_bytes(len: u64) -> u32 {
    len.min(i32::MAX as u64) as u32
}

fn words<const N: usize>(bytes: &[u8]) -> [u32; N] {
    std::array::from_fn(|i| u32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]))
}

/// `defined`: the attachment holds contents (its initial layout is not UNDEFINED).
fn load_op<T: Copy>(op: VkAttachmentLoadOp, clear: T, first: bool, defined: bool) -> LoadOp<T> {
    if !first {
        return LoadOp::Load;
    }
    match op {
        // (NONE keeps the contents as LOAD does; what it leaves undefined, a load defines.)
        VK_ATTACHMENT_LOAD_OP_LOAD | VK_ATTACHMENT_LOAD_OP_NONE => LoadOp::Load,
        // DONT_CARE on contents the application says are valid: the drivers keep them (a render that tests against
        // the depth buffer reads what was there).
        VK_ATTACHMENT_LOAD_OP_DONT_CARE if defined => LoadOp::Load,
        // CLEAR, and DONT_CARE (whose contents are undefined: clearing is the cheap choice on tiled GPUs).
        _ => LoadOp::Clear(clear),
    }
}

/// Every attachment is stored, also when Vulkan says its contents are not needed after the subpass: a subpass is
/// often several WebGPU passes (a draw that runs compute passes first, a texel buffer refresh, a buffer usage
/// conflict end the open one and the rest resumes with `Load`), and a pass that discards its output loses what the
/// next one loads.
fn store_op(_op: VkAttachmentStoreOp, _last: bool) -> bool {
    true
}

/// A clear component WebGPU accepts: it rejects NaN and infinities (and with them the whole command buffer), which
/// Vulkan allows, notably in the components a format does not have. Infinity becomes the largest float (a 16-bit
/// float format converts it back to infinity), NaN zero.
fn finite(x: f32) -> f64 {
    if x.is_nan() {
        0.0
    } else if x.is_infinite() {
        f32::MAX.copysign(x) as f64
    } else {
        x as f64
    }
}

/// The clear color as WebGPU wants it for a texture of `kind`.
fn clear_color(v: &VkClearColorValue, kind: FormatKind) -> [f64; 4] {
    // SAFETY: every member of the union is 16 bytes of plain data.
    unsafe {
        match kind {
            FormatKind::Sint => v.int32.map(|x| x as f64),
            FormatKind::Uint => v.uint32.map(|x| x as f64),
            _ => v.float32.map(finite),
        }
    }
}

/// The clear color of an image of `info`'s format, as its texture holds it.
pub(crate) fn format_clear(v: &VkClearColorValue, info: &formats::FormatInfo) -> [f64; 4] {
    if info.is_scaled() {
        // A scaled format takes floats, but callers that treat the scaled formats as integer ones clear them with integers:
        // a color of words too small to be the floats of any clear is the whole numbers those words hold.
        // SAFETY: every member of the union is 16 bytes of plain data.
        let words = unsafe { v.uint32 };
        if words.iter().all(|w| w & 0x7f80_0000 == 0) {
            return formats::clear_value(info, words.map(f64::from));
        }
    }
    formats::clear_value(info, clear_color(v, info.gpu.kind()))
}

/// The clear color of an image of `info`'s format in the channel order of its texture.
fn texture_clear(v: &VkClearColorValue, info: &formats::FormatInfo) -> [f64; 4] {
    formats::texture_order(info, format_clear(v, info))
}

pub(crate) fn zero_clear() -> VkClearValue {
    // SAFETY: a union of plain data; all zero is valid.
    unsafe { core::mem::zeroed() }
}

impl<'a> Exec<'a> {
    pub fn new(dev: &'a Arc<Device>, stream: &'a mut CommandStream) -> Exec<'a> {
        Exec {
            dev,
            stream,
            gfx: None,
            compute: None,
            shaders: Default::default(),
            gfx_shaders: false,
            sets: [Vec::new(), Vec::new(), Vec::new()],
            desc_buffers: Vec::new(),
            desc_sets: [Vec::new(), Vec::new(), Vec::new()],
            desc_cache: HashMap::new(),
            heap_resource: None,
            heap_sampler: None,
            heap_sets: HashMap::new(),
            heap_retired: Vec::new(),
            push: [0; PUSH_CONSTANT_BYTES as usize],
            push_banks: Vec::new(),
            viewports: Vec::new(),
            scissors: Vec::new(),
            viewport_count: 0,
            target: [0; 2],
            blend: [0.0; 4],
            stencil: [StencilValues { read: 0xFF, write: 0xFF, reference: 0 }; 2],
            bias: (0.0, 0.0, 0.0),
            bias_representation: None,
            draw_shader_bias: Default::default(),
            draw_bias_clamp: 0.0,
            draw_bias_count: 0.0,
            draw_depth_scale: 1.0,
            draw_depth_remap: None,
            draw_depth_mapped: false,
            draw_soft_depth: None,
            bound_table: None,
            bindless_image_places: Vec::new(),
            bda_inline: HashMap::new(),
            bindless_image_pitches: Vec::new(),
            draw_bias_scale: 1.0,
            draw_depth_store: (0.0, 1.0),
            draw_neg_one: false,
            line_width: 1.0,
            draw_line_width: 1.0,
            draw_fragment_flags: 0,
            draw_discard: [0; vk_shader::DISCARD_WORDS as usize],
            draw_nv: [0; vk_shader::NV_WORDS as usize],
            draw_fsr: [0; vk_shader::FSR_WORDS as usize],
            draw_fdm: [0; vk_shader::FDM_WORDS as usize],
            draw_dst: [0; vk_shader::DST_WORDS as usize],
            draw_early: [0; 3],
            dst_views: Default::default(),
            tile_views: Default::default(),
            flip_winding: false,
            draw_sample_position: (0.5, 0.5),
            dispatch_base: [0; 3],
            dispatch_groups: [0; 3],
            line_stipple: (1, 0xffff),
            draw_line_stipple: [0; 2],
            draw_conservative: [0.0; vk_shader::CONSERVATIVE_WORDS as usize],
            draw_ms: [0; vk_shader::MS_WORDS as usize],
            dynamic: DynamicState::default(),
            vl_cache: None,
            vbufs: Vec::new(),
            vstrides: Vec::new(),
            vsizes: Vec::new(),
            vrange: None,
            tess_args: None,
            instance_room: None,
            inputs_counted: false,
            prim_base: 0,
            forced_list: None,
            gpu_list: None,
            mesh_batch: None,
            mesh_next: None,
            restart_list: None,
            merged_vertices: None,
            patch_points: 0,
            draw_id: 0,
            view_only: None,
            draw_params: [0; 3],
            domain_upper_left: true,
            texel_pending: Vec::new(),
            image_pending: Vec::new(),
            pool_bases: HashMap::new(),
            alias_pending: Vec::new(),
            tensor_pending: Vec::new(),
            block_pending: Vec::new(),
            peer_merges: Vec::new(),
            segment_writes: Vec::new(),
            part_views: Vec::new(),
            mirror_merges: Vec::new(),
            mirror_alias_merges: Vec::new(),
            alias_rp: Vec::new(),
            bda_pending: Vec::new(),
            bda_writes: false,
            bda_staged: HashMap::new(),
            bda_bare: false,
            abort_possible: false,
            index: None,
            null_index: None,
            index_size: VK_WHOLE_SIZE,
            cond_skip: false,
            cond: None,
            xfb_bound: vec![None; xfb::XFB_BUFFERS],
            xfb_split: Vec::new(),
            xfb: None,
            host_queries: Vec::new(),
            stats_fragments: None,
            perf: Default::default(),
            perf_queries: Vec::new(),
            timestamp_pools: Vec::new(),
            kept: Vec::new(),
            rp: None,
            applied: Applied::default(),
            slot: None,
            epilogue: Vec::new(),
            pass_query_set: None,
            open_query: None,
            exact_occ: None,
            scope: HashMap::new(),
            scope_serial: 0,
            snapshots: Default::default(),
            writebacks: Vec::new(),
            view_snapshots: Default::default(),
            scoped_groups: Default::default(),
            group_memo: Default::default(),
            repeat: None,
            lane_applied: Vec::new(),
            resumed: None,
            resume_descs: Vec::new(),
            templates: Default::default(),
            last_state: (BufferId(0), 0),
            state_spare: Vec::new(),
            recent_records: Vec::new(),
            draw_slot: None,
            draw_spare: Vec::new(),
            push_epoch: 0,
            pull_memo: std::cell::Cell::new(None),
            host_scope: None,
            in_draw: false,
            vertex_in_range: false,
            decoded_depths: Vec::new(),
            ms_inputs: Vec::new(),
            ms_snapped: None,
            ms_snapped_all: None,
            fed_back: Vec::new(),
            pending_scope: Vec::new(),
            scope_uses: Vec::new(),
            dummies: Default::default(),
        }
    }

    /// The recordings the executor runs for a batch: the mapped memory is compared where they use it.
    pub fn set_host_scope(&mut self, recs: &[Arc<Recorded>]) {
        self.host_scope = Some(recs.to_vec());
    }

    /// Starts from the state the last submission to the queue `queue` left (`VK_NV_command_buffer_inheritance`).
    pub fn inherit(&mut self, queue: u64) {
        if !self.dev.enabled.has_feature("commandBufferInheritance") {
            return;
        }
        let Some(s) = lock(&self.dev.inherited).get(&queue).cloned() else { return };
        self.gfx = s.gfx;
        self.compute = s.compute;
        self.shaders = s.shaders;
        self.gfx_shaders = s.gfx_shaders;
        self.sets = s.sets;
        self.desc_buffers = s.desc_buffers;
        self.desc_sets = s.desc_sets;
        self.heap_resource = s.heap_resource;
        self.heap_sampler = s.heap_sampler;
        self.push = s.push;
        self.push_epoch = self.push_epoch.wrapping_add(1);
        self.push_banks = s.push_banks;
        self.viewports = s.viewports;
        self.scissors = s.scissors;
        self.viewport_count = s.viewport_count;
        self.blend = s.blend;
        self.stencil = s.stencil;
        self.bias = s.bias;
        self.bias_representation = s.bias_representation;
        self.line_width = s.line_width;
        self.line_stipple = s.line_stipple;
        self.dynamic = s.dynamic;
        self.vbufs = s.vbufs;
        self.vstrides = s.vstrides;
        self.vsizes = s.vsizes;
        self.index = s.index;
        self.null_index = s.null_index;
        self.index_size = s.index_size;
        self.patch_points = s.patch_points;
        self.domain_upper_left = s.domain_upper_left;
    }

    /// Leaves the state of the submission to the next one to the queue `queue`.
    pub fn leave(&self, queue: u64) {
        if !self.dev.enabled.has_feature("commandBufferInheritance") {
            return;
        }
        let state = Inherited {
            gfx: self.gfx.clone(),
            compute: self.compute.clone(),
            shaders: self.shaders.clone(),
            gfx_shaders: self.gfx_shaders,
            sets: self.sets.clone(),
            desc_buffers: self.desc_buffers.clone(),
            desc_sets: self.desc_sets.clone(),
            heap_resource: self.heap_resource.clone(),
            heap_sampler: self.heap_sampler.clone(),
            push: self.push,
            push_banks: self.push_banks.clone(),
            viewports: self.viewports.clone(),
            scissors: self.scissors.clone(),
            viewport_count: self.viewport_count,
            blend: self.blend,
            stencil: self.stencil,
            bias: self.bias,
            bias_representation: self.bias_representation.clone(),
            line_width: self.line_width,
            line_stipple: self.line_stipple,
            dynamic: self.dynamic.clone(),
            vbufs: self.vbufs.clone(),
            vstrides: self.vstrides.clone(),
            vsizes: self.vsizes.clone(),
            index: self.index.clone(),
            null_index: self.null_index,
            index_size: self.index_size,
            patch_points: self.patch_points,
            domain_upper_left: self.domain_upper_left,
        };
        lock(&self.dev.inherited).insert(queue, state);
    }

    /// Whether `c` leaves the buffers of the arena copy of the dispatches before it alone: another dispatch (which
    /// copies them back first when it does not read them from the arena, see `sync_bda`) or a change of state.
    fn keeps_arena_copy(&self, c: &Cmd) -> bool {
        match c {
            Cmd::Dispatch { .. } | Cmd::BindPipeline(_) | Cmd::BindDescriptorSets { .. } | Cmd::PushConstants { .. } => true,
            // (A barrier brings the aliases of sparse buffers up to date from the buffers.)
            Cmd::Barrier => self.dev.aliased_buffers().is_empty() && self.dev.alias_groups().is_empty(),
            _ => false,
        }
    }

    /// The pools whose GPU timestamps the submission wrote (to read back once it is submitted).
    pub fn take_timestamp_pools(&mut self) -> Vec<Arc<QueryPool>> {
        std::mem::take(&mut self.timestamp_pools)
    }

    /// Ends the open pass (end of the submission).
    pub fn finish(&mut self) {
        self.stream.end_pass();
        self.flush_bda();
        self.flush_texel_writes();
        self.flush_image_mirrors();
        self.sync_alias_groups();
        for img in std::mem::take(&mut self.block_pending) {
            self.block_in(&img);
        }
        for (_, t, v) in self.dummies.take() {
            self.stream.release_after_submit(gpu::Resource::TextureView(v));
            self.stream.release_after_submit(gpu::Resource::Texture(t));
        }
        for b in std::mem::take(&mut self.kept) {
            self.stream.release_after_submit(gpu::Resource::Buffer(b));
        }
    }

    /// A buffer that stays valid when the commands recorded so far are submitted before the draw that uses it is done
    /// (the stream's scratch buffers go back to its pool then).
    fn keep_buffer(&mut self, label: &'static str, size: u64, usage: u32) -> BufferId {
        let b = self.dev.adapter.create_buffer(&gpu::BufferDesc { label, size: size.max(4).next_multiple_of(4), usage });
        self.kept.push(b);
        b
    }

    /// The attachment of a render pass without attachments (WebGPU does not have those): a texture of the
    /// framebuffer's size that is never stored, matching what the pipelines declare ([`crate::pipeline::dummy_format`]).
    fn dummy_attachment(&self) -> gpu::TextureViewId {
        let size = (self.target_size(), 1);
        if let Some((_, _, v)) = self.dummies.borrow().iter().find(|(s, _, _)| *s == size) {
            return *v;
        }
        let size = size.0;
        let a = &self.dev.adapter;
        let texture = a.create_texture(&gpu::TextureDesc {
            label: "vk dummy attachment",
            size: Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: gpu::TextureDimension::D2,
            format: crate::pipeline::dummy_format().gpu,
            usage: gpu::texture_usage::RENDER_ATTACHMENT,
            view_formats: Vec::new(),
        });
        let view = a.create_texture_view(
            texture,
            &gpu::TextureViewDesc {
                format: None,
                dimension: Some(gpu::ViewDimension::D2),
                aspect: TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(1),
            },
        );
        self.dummies.borrow_mut().push(((size, 1), texture, view));
        view
    }

    pub fn run(&mut self, cmds: &[Cmd]) {
        self.repeat = None;
        self.templates.bump();
        self.zero_fresh_stencil();
        for (i, c) in cmds.iter().enumerate() {
            let at = times::start();
            self.exec_conditional(c, &cmds[i + 1..]);
            if at.is_some() {
                times::command(command_kind(c), at);
            }
            // The emulation makes many passes of a draw (a pass for each sample, step and layer): a command buffer of thousands of draws
            // would record them all before one submission, holding every pass, bind group and copy until the GPU is done with the lot (and
            // the GPU would run them as one job). The stream says when it has enough; what it holds is submitted, and the render pass
            // that was open goes on.
            if self.stream.flush_wanted() {
                diag("the command buffer is submitted in parts (the stream holds enough)");
                let at = times::start();
                if self.flush_stream_between_commands() {
                    self.resume_pass();
                }
                times::command(times::KINDS.len() - 1, at);
            }
        }
    }

    /// How the attachments of the subpass differ from the targets of `g`, when the device lets a pipeline be for other attachments
    /// than the pass's (`dynamicRenderingUnusedAttachments`).
    fn pass_fit(&self, g: &crate::pipeline::Graphics) -> Option<Arc<crate::pipeline::PassFit>> {
        if !self.dev.enabled.has_feature("dynamicRenderingUnusedAttachments") {
            return None;
        }
        let a = self.rp.as_ref()?;
        let pass = a.rp.targets(a.subpass, 1).with_locations(&a.locations);
        // (An aspect the pass does not attach matters where the pipeline tests or writes it.)
        let tested = if g.has_depth { VK_IMAGE_ASPECT_DEPTH_BIT } else { 0 } | if g.has_stencil { VK_IMAGE_ASPECT_STENCIL_BIT } else { 0 };
        let pass = pass.clone().with_unused_aspects(pass.unused_aspects & tested);
        crate::pipeline::PassFit::of(&pass, &g.base.targets, g.base.depth_stencil.as_ref())
    }

    /// The pipeline of the bound shader objects for the attachments of the subpass (a draw needs one).
    fn resolve_shader_pipeline(&mut self) {
        let Some(a) = self.rp.as_ref() else { return };
        let targets = a.rp.targets(a.subpass, a.rp.samples(a.subpass)).with_locations(&a.locations);
        match crate::shader_object::graphics_pipeline(self.dev, &self.shaders, &targets) {
            Ok(p) => self.gfx = Some(p),
            Err(e) => diag(&format!("the bound shader objects make no pipeline ({e})")),
        }
    }

    fn exec(&mut self, c: &Cmd, rest: &[Cmd]) {
        if !matches!(c, Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::PushConstants { .. }) {
            self.repeat = None;
        }
        // (Draws, push constants and the bindings a template key holds keep the state epoch of the templates.)
        if !matches!(
            c,
            Cmd::Draw { .. }
                | Cmd::DrawIndexed { .. }
                | Cmd::DrawIndirect { .. }
                | Cmd::DrawIndexedIndirect { .. }
                | Cmd::DrawId(_)
                | Cmd::PushConstants { .. }
                | Cmd::BindPipeline(_)
                | Cmd::BindDescriptorSets { .. }
                | Cmd::BindVertexBuffers { .. }
                | Cmd::BindIndexBuffer { .. }
                // (Commands that change contents, not state: see `template`.)
                | Cmd::Barrier
                | Cmd::Dispatch { .. }
                | Cmd::DispatchIndirect { .. }
                | Cmd::CopyBuffer { .. }
                | Cmd::CopyImage { .. }
                | Cmd::CopyBufferToImage { .. }
                | Cmd::CopyImageToBuffer { .. }
                | Cmd::BlitImage { .. }
                | Cmd::ResolveImage { .. }
                | Cmd::ClearColorImage { .. }
                | Cmd::ClearDepthStencilImage { .. }
                | Cmd::FillBuffer { .. }
                | Cmd::UpdateBuffer { .. }
                | Cmd::SetEvent { .. }
                | Cmd::WriteTimestamp { .. }
                | Cmd::ResetQueryPool { .. }
                | Cmd::CopyQueryPoolResults { .. }
                | Cmd::Checkpoint { .. }
        ) {
            self.templates.bump();
        }
        if self.gfx_shaders && self.gfx.is_none() && matches!(c, Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::DrawIndirect { .. } | Cmd::DrawIndexedIndirect { .. } | Cmd::DrawIndirectCount { .. } | Cmd::DrawByteCount { .. } | Cmd::DrawMeshTasks { .. } | Cmd::DrawMeshTasksIndirect { .. } | Cmd::DrawMeshTasksIndirectCount { .. }) {
            self.resolve_shader_pipeline();
        }
        self.perf.note(c);
        self.native_before(c);
        // The arena copy of consecutive dispatches stays until a command that may use the buffers themselves.
        if !self.bda_pending.is_empty() && !self.keeps_arena_copy(c) {
            self.flush_bda();
        }
        // (The commands on an image of several parts are made on the parts.)
        if let Some(list) = Self::split_parts(c) {
            for part in &list {
                self.exec(part, rest);
            }
            return;
        }
        self.bind_wide_variant(c);
        // (The arguments in a buffer of several WebGPU buffers are read from a stand-in of one.)
        if let Some(whole) = self.segmented_arguments(c) {
            return self.exec(&whole, rest);
        }
        match c {
            Cmd::BeginRenderPass { rp, fb, views, clears, area, view_areas } => {
                if self.gfx_shaders {
                    self.gfx = None;
                }
                let views = if fb.imageless { views.clone() } else { fb.views.clone() };
                // The attachments that have peers (an alias of an image, an image bound over the same memory), are linear images
                // (whose memory the application writes) or are slabs (the slices of a 3D image) are brought up to date here and are
                // the writers when the pass ends.
                let mut peered: Vec<Arc<Image>> = Vec::new();
                for v in views.iter() {
                    let img = v.target();
                    if (img.peer_group().is_some() || img.linear_backing().is_some() || img.block_link().is_some() || img.slab_link().is_some() || img.has_unbound_parts()) && !peered.iter().any(|p| Arc::ptr_eq(p, img)) {
                        peered.push(img.clone());
                    }
                }
                for img in &peered {
                    self.linear_in(img);
                }
                self.alias_rp = peered;
                let clears = self.range_clears(rp, &views, clears);
                // (Per-view render areas are the areas of the views of a multiview pass, where the feature is on.)
                let multiview = rp.subpasses.iter().any(|s| s.view_mask != 0) && self.dev.enabled.has_feature("multiviewPerViewRenderAreas");
                let view_areas = if multiview { view_areas.clone() } else { Vec::new() };
                self.rp = Some(ActiveRp { rp: rp.clone(), fb: fb.clone(), views, clears, subpass: 0, started: false, layer: 0, sample: 0, group: 0, area: *area, view_areas, locations: Vec::new(), single: Vec::new(), fits: Vec::new(), density_offsets: Vec::new(), native: Vec::new() });
                self.begin_subpass(rest);
            }
            Cmd::NextSubpass => {
                if self.gfx_shaders {
                    self.gfx = None;
                }
                self.finish_subpass();
                if let Some(a) = self.rp.as_mut() {
                    a.subpass += 1;
                    a.started = false;
                }
                self.begin_subpass(rest);
            }
            Cmd::EndRenderPass => {
                self.finish_subpass();
                self.stream.end_pass();
                for img in std::mem::take(&mut self.alias_rp) {
                    self.linear_out(&img);
                    self.discard_image_writes(&img, None);
                }
                self.rp = None;
                self.flush_texel_writes();
            }
            // (The offsets are read ahead, when the subpass begins: see `begin_subpass`.)
            Cmd::FragmentDensityOffsets(_) => {}
            Cmd::SetAttachmentLocations(l) => {
                let Some(a) = self.rp.as_mut() else { return };
                // The pass lays its color targets out by location: another mapping is another pass (the attachments keep
                // their contents).
                let identity = l.iter().enumerate().all(|(i, &v)| v == i as u32);
                let want: Vec<u32> = if identity { Vec::new() } else { l.clone() };
                if a.locations == want {
                    return;
                }
                a.locations = want;
                let started = a.started;
                let first_group = self.subpass_groups()[0];
                if let Some(a) = self.rp.as_mut() {
                    a.group = first_group;
                }
                if self.gfx_shaders {
                    self.gfx = None;
                }
                if started {
                    self.stream.end_pass();
                    self.resume_pass();
                }
            }
            Cmd::BindPipeline(p) => {
                if p.bind_point == VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM {
                    // (A dispatch runs the graph of its session's pipeline: the bound one only has to be that.)
                } else if p.bind_point == VK_PIPELINE_BIND_POINT_COMPUTE {
                    self.compute = Some(p.arc());
                    self.shaders[crate::shader_object::COMPUTE_SLOT] = None;
                } else {
                    self.gfx = Some(p.arc());
                    self.gfx_shaders = false;
                    self.shaders[..crate::shader_object::COMPUTE_SLOT].fill(None);
                    self.shaders[crate::shader_object::COMPUTE_SLOT + 1..].fill(None);
                }
            }
            Cmd::BindShaders(list) => {
                let mut graphics = false;
                for (slot, shader) in list.iter() {
                    self.shaders[slot] = shader.map(|s| s.arc());
                    if slot == crate::shader_object::COMPUTE_SLOT {
                        self.compute = self.shaders[slot].as_ref().and_then(|s| match crate::shader_object::compute_pipeline(self.dev, s) {
                            Ok(p) => Some(p),
                            Err(e) => {
                                diag(&format!("the compute shader object makes no pipeline ({e})"));
                                None
                            }
                        });
                    } else {
                        graphics = true;
                    }
                }
                if graphics {
                    self.gfx = None;
                    self.gfx_shaders = true;
                }
            }
            Cmd::BindDescriptorSets { bind_point, first, sets, dynamic_offsets } => {
                let bp = bind_index(*bind_point);
                let mut offs = dynamic_offsets.iter().copied();
                for (i, s) in sets.iter().enumerate() {
                    let n = s.as_ref().map_or(0, |s| s.layout.bindings.iter().filter(|b| is_dynamic(b.ty)).map(|b| b.count as usize).sum::<usize>());
                    let dynamic: Vec<u32> = offs.by_ref().take(n).collect();
                    let idx = *first as usize + i;
                    if self.sets[bp].len() <= idx {
                        self.sets[bp].resize_with(idx + 1, || None);
                    }
                    self.sets[bp][idx] = s.as_ref().map(|s| BoundSet { set: s.clone(), dynamic });
                    if let Some(d) = self.desc_sets[bp].get_mut(idx) {
                        *d = None;
                    }
                }
            }
            Cmd::BindDescriptorBuffers(buffers) => self.desc_buffers = buffers.clone(),
            Cmd::SetDescriptorBufferOffsets { bind_point, first, layouts, indices, offsets } => {
                let bp = bind_index(*bind_point);
                for (i, layout) in layouts.iter().enumerate() {
                    let idx = *first as usize + i;
                    if self.desc_sets[bp].len() <= idx {
                        self.desc_sets[bp].resize_with(idx + 1, || None);
                    }
                    // (A push descriptor set has no descriptors in a buffer.)
                    if layout.flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT != 0 {
                        continue;
                    }
                    let (Some(&index), Some(&offset)) = (indices.get(i), offsets.get(i)) else { break };
                    self.desc_sets[bp][idx] = Some(DescriptorBufferSet { layout: layout.clone(), index, offset });
                }
            }
            Cmd::BindEmbeddedSamplers { bind_point, set, layout } => {
                let bp = bind_index(*bind_point);
                let idx = *set as usize;
                if self.sets[bp].len() <= idx {
                    self.sets[bp].resize_with(idx + 1, || None);
                }
                if self.desc_sets[bp].len() <= idx {
                    self.desc_sets[bp].resize_with(idx + 1, || None);
                }
                self.desc_sets[bp][idx] = None;
                let set = crate::descbuf::embedded(self.dev, &mut self.desc_cache, layout);
                self.sets[bp][idx] = Some(BoundSet { set, dynamic: Vec::new() });
            }
            Cmd::BindResourceHeap(heap) => self.heap_resource = heap.clone(),
            Cmd::BindSamplerHeap(heap) => self.heap_sampler = heap.clone(),
            Cmd::PushConstants { offset, data, bank } => {
                let o = *offset as usize;
                if o < PUSH_CONSTANT_BYTES as usize && *bank < vk_shader::MAX_PUSH_BANKS {
                    let n = data.len().min(PUSH_CONSTANT_BYTES as usize - o);
                    if *bank == 0 {
                        self.push_epoch = self.push_epoch.wrapping_add(1);
                    }
                    let to = match *bank as usize {
                        0 => &mut self.push,
                        b => {
                            if self.push_banks.len() < b {
                                self.push_banks.resize(b, [0; PUSH_CONSTANT_BYTES as usize]);
                            }
                            &mut self.push_banks[b - 1]
                        }
                    };
                    to[o..o + n].copy_from_slice(&data[..n]);
                }
            }
            Cmd::BindVertexBuffers { first, buffers, strides, sizes } => {
                for (i, b) in buffers.iter().enumerate() {
                    let idx = *first as usize + i;
                    if self.vbufs.len() <= idx {
                        self.vbufs.resize(idx + 1, None);
                    }
                    self.vbufs[idx] = b.clone();
                    if self.vsizes.len() <= idx {
                        self.vsizes.resize(idx + 1, VK_WHOLE_SIZE);
                    }
                    self.vsizes[idx] = sizes.get(i).copied().unwrap_or(VK_WHOLE_SIZE);
                    if let Some(&s) = strides.get(i) {
                        if self.vstrides.len() <= idx {
                            self.vstrides.resize(idx + 1, 0);
                        }
                        self.vstrides[idx] = s;
                        // The stride is one state with the vertex input's: the later of the two commands wins.
                        if let Some(b) = self.dynamic.vertex_input.as_mut().and_then(|vi| vi.bindings.iter_mut().find(|b| b.binding as usize == idx)) {
                            if b.stride != s {
                                b.stride = s;
                                self.dynamic.vi_serial += 1;
                                self.templates.bump();
                            }
                        }
                    }
                }
            }
            Cmd::BindIndexBuffer { buffer, offset, size, index_type } => {
                if self.dynamic.restart_index.is_some() {
                    self.templates.bump();
                }
                self.index = buffer.clone().map(|b| (b, *offset, *index_type));
                self.null_index = buffer.is_none().then_some(*index_type);
                self.index_size = *size;
                self.dynamic.restart_index = None;
            }
            Cmd::SetViewport { first, viewports, with_count } => {
                // (The viewports past the count stay: a secondary that inherits them reads what was set before the count shrank.)
                put_range(&mut self.viewports, *first, viewports);
                let end = *first as usize + viewports.len();
                self.viewport_count = if *with_count { end } else { self.viewport_count.max(end) };
            }
            Cmd::SetScissor { first, scissors, .. } => put_range(&mut self.scissors, *first, scissors),
            Cmd::InheritViewportScissor { count } => self.viewport_count = *count as usize,
            Cmd::SetBlendConstants(c) => self.blend = *c,
            Cmd::SetStencilReference { faces, value } => self.set_stencil(*faces, |s| s.reference = *value),
            Cmd::SetStencilCompareMask { faces, value } => self.set_stencil(*faces, |s| s.read = *value),
            Cmd::SetStencilWriteMask { faces, value } => self.set_stencil(*faces, |s| s.write = *value),
            Cmd::SetDepthBias { constant, clamp, slope, representation } => {
                self.bias = (*constant, *slope, *clamp);
                self.bias_representation = *representation;
            }
            Cmd::SetLineWidth(w) => self.line_width = *w,
            Cmd::SetLineStipple { factor, pattern } => self.line_stipple = (*factor, *pattern),
            Cmd::SetCullMode(m) => self.dynamic.cull = Some(*m),
            Cmd::SetFrontFace(f) => self.dynamic.front_ccw = Some(*f == VK_FRONT_FACE_COUNTER_CLOCKWISE),
            Cmd::SetFrontFaceIndirect(f) => self.dynamic.indirect_front_ccw = *f,
            Cmd::SetPrimitiveTopology(t) => self.dynamic.topology = Some(*t),
            Cmd::SetDepthTestEnable(e) => self.dynamic.depth_test = Some(*e),
            Cmd::SetDepthWriteEnable(e) => self.dynamic.depth_write = Some(*e),
            Cmd::SetDepthCompareOp(op) => self.dynamic.depth_compare = Some(*op),
            Cmd::SetStencilTestEnable(e) => self.dynamic.stencil_test = Some(*e),
            Cmd::SetStencilOp { faces, fail, pass, depth_fail, compare } => {
                let s = crate::pipeline::stencil_state(*fail, *pass, *depth_fail, *compare);
                if faces & VK_STENCIL_FACE_FRONT_BIT != 0 {
                    self.dynamic.stencil_ops[0] = Some(s);
                }
                if faces & VK_STENCIL_FACE_BACK_BIT != 0 {
                    self.dynamic.stencil_ops[1] = Some(s);
                }
            }
            Cmd::SetRasterizerDiscardEnable(e) => self.dynamic.discard = Some(*e),
            Cmd::SetPrimitiveRestartEnable(e) => self.dynamic.restart = Some(*e),
            Cmd::SetPrimitiveRestartIndex(i) => self.dynamic.restart_index = Some(*i),
            Cmd::SetDepthBiasEnable(e) => self.dynamic.bias_enable = Some(*e),
            Cmd::Dyn(c) => self.apply_dyn(c),
            Cmd::SetPatchControlPoints(n) => self.patch_points = *n,
            Cmd::SetTessellationDomainOrigin(o) => self.domain_upper_left = *o == VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT,
            Cmd::BeginConditional { buffer, offset, inverted } => self.begin_conditional(buffer, *offset, *inverted),
            Cmd::EndConditional => self.end_conditional(),
            // What a failing condition discards: draws, dispatches and clears of attachments (the other commands
            // ignore it).
            Cmd::Draw { .. }
            | Cmd::DrawIndexed { .. }
            | Cmd::DrawIndirect { .. }
            | Cmd::DrawIndexedIndirect { .. }
            | Cmd::DrawIndirectCount { .. }
            | Cmd::DrawByteCount { .. }
            | Cmd::DrawMeshTasks { .. }
            | Cmd::DrawMeshTasksIndirect { .. }
            | Cmd::DrawMeshTasksIndirectCount { .. }
            | Cmd::Dispatch { .. }
            | Cmd::DispatchIndirect { .. }
            | Cmd::ClearAttachments { .. }
                if self.cond_skip =>
            {
                self.draw_id = 0;
            }
            Cmd::DrawId(n) => self.draw_id = *n,
            Cmd::Draw { vertex_count, instance_count, first_vertex, first_instance } => self.direct_draw(*vertex_count, *instance_count, *first_vertex, *first_instance),
            Cmd::DrawIndexed { index_count, instance_count, first_index, vertex_offset, first_instance } => {
                self.indexed_draw(*index_count, *instance_count, *first_index, *vertex_offset, *first_instance);
            }
            Cmd::DrawIndirect { buffer, offset, draw_count, stride } => {
                let step = if *stride == 0 { 16 } else { *stride as u64 };
                if (self.xfb_counting() || self.indirect_on_host()) && !self.gfx_is_tessellated() && !self.gfx_pulls() {
                    // The primitives are counted (and captured) from the parameters: read them. (And a draw of a device without
                    // `indirect-first-instance`, whose hardware would not take the first instance from the buffer.)
                    for i in 0..*draw_count as u64 {
                        let Some(w) = self.read_words(buffer, offset + i * step, 4) else { return };
                        self.draw_id = i as u32;
                        self.direct_draw(w[0], w[1], w[2], w[3]);
                    }
                    return;
                }
                if self.gfx_is_tessellated() || self.gfx_pulls() {
                    // The vertices are pulled by passes sized from the parameters: read on the host (read back when the GPU
                    // wrote them).
                    for i in 0..*draw_count as u64 {
                        let Some(w) = self.read_words(buffer, offset + i * step, 4) else {
                            diag("indirect tessellated and pulled draws need readable draw parameters");
                            return;
                        };
                        self.draw_id = i as u32;
                        // (A draw of a pipeline with robust vertex access whose fetches turn out to be in range is drawn natively.)
                        self.plain_direct_draw(w[0], w[1], w[2], w[3]);
                    }
                    return;
                }
                let Some(gpu) = buffer.gpu() else { return };
                if self.gfx_uses_draw_id() && *draw_count > 1 {
                    for i in 0..*draw_count as u64 {
                        self.draw_id = i as u32;
                        let at = offset + i * step;
                        self.draw(false, |ex, _| ex.stream.pass_command(Command::DrawIndirect { buffer: gpu, offset: at }));
                    }
                    return;
                }
                self.draw(false, |ex, fan| {
                    for i in 0..*draw_count as u64 {
                        if fan {
                            // The draw parameters are read on the host: a fan is expanded into indices.
                            let Some(w) = buffer.host_bytes(offset + i * step, 16).map(|b| words::<4>(&b)) else {
                                diag("indirect triangle fans need host-written draw parameters");
                                return;
                            };
                            ex.fan_draw(w[2], w[0], w[1], w[3]);
                        } else {
                            ex.stream.pass_command(Command::DrawIndirect { buffer: gpu, offset: offset + i * step });
                        }
                    }
                });
            }
            Cmd::DrawIndexedIndirect { buffer, offset, draw_count, stride } => {
                let step = if *stride == 0 { 20 } else { *stride as u64 };
                // Draws whose vertices are pulled, and those whose indices primitive restart rewrites, are made from
                // the parameters read on the host (read back when the GPU wrote them).
                let pulled = self.gfx_is_tessellated() || self.gfx_pulls();
                if pulled || self.restart_matters() || self.xfb_counting() || self.indirect_on_host() {
                    let params: Option<Vec<[u32; 5]>> =
                        (0..*draw_count as u64).map(|i| self.read_words(buffer, offset + i * step, 5).map(|w| [w[0], w[1], w[2], w[3], w[4]])).collect();
                    match params {
                        Some(params) => {
                            for (i, w) in params.into_iter().enumerate() {
                                self.draw_id = i as u32;
                                self.indexed_draw(w[0], w[1], w[2], w[3] as i32, w[4]);
                            }
                            return;
                        }
                        None if pulled => {
                            diag("indirect tessellated and pulled draws need readable draw parameters");
                            return;
                        }
                        None => {}
                    }
                }
                let Some(gpu) = buffer.gpu() else { return };
                if self.gfx_uses_draw_id() && *draw_count > 1 {
                    for i in 0..*draw_count as u64 {
                        self.draw_id = i as u32;
                        let at = offset + i * step;
                        self.draw(true, |ex, _| ex.stream.pass_command(Command::DrawIndexedIndirect { buffer: gpu, offset: at }));
                    }
                    return;
                }
                self.draw(true, |ex, fan| {
                    for i in 0..*draw_count as u64 {
                        if fan {
                            let Some(w) = buffer.host_bytes(offset + i * step, 20).map(|b| words::<5>(&b)) else {
                                diag("indirect triangle fans need host-written draw parameters");
                                return;
                            };
                            ex.fan_draw_indexed(w[0], w[1], w[2], w[3] as i32, w[4]);
                        } else {
                            ex.stream.pass_command(Command::DrawIndexedIndirect { buffer: gpu, offset: offset + i * step });
                        }
                    }
                });
            }
            Cmd::DrawIndirectCount { buffer, offset, count_buffer, count_offset, max_draw_count, stride, indexed } => {
                self.draw_indirect_count(buffer, *offset, count_buffer, *count_offset, *max_draw_count, *stride, *indexed, rest);
            }
            Cmd::DrawMeshTasks { groups, first } => self.mesh_draw(*groups, *first),
            Cmd::DrawMeshTasksIndirect { buffer, offset, draw_count, stride, nv } => self.mesh_draw_indirect(buffer, *offset, *draw_count, *stride, *nv),
            Cmd::DrawMeshTasksIndirectCount { buffer, offset, count_buffer, count_offset, max_draw_count, stride, nv } => {
                self.mesh_draw_indirect_count(buffer, *offset, count_buffer, *count_offset, *max_draw_count, *stride, *nv)
            }
            Cmd::Dispatch { base, groups } => {
                self.dispatch(*base, *groups);
                // The buffers the dispatch read through the arena are copied back when a later command needs them (the
                // dispatches after it mostly read the same ones there: see `keeps_arena_copy`), unless the dispatch also
                // writes buffers by other copies, which the copy back would overwrite.
                let keep = self.writebacks.is_empty() && self.texel_pending.is_empty() && self.image_pending.is_empty();
                self.flush_writebacks();
                // (The arena holds the texels of a buffer as it was before: what the texel views wrote is put back after it.)
                if !keep {
                    self.flush_bda();
                }
                self.flush_texel_writes();
                self.flush_image_mirrors();
            }
            Cmd::DispatchIndirect { buffer, offset } => {
                // (The groups are read before the pass opens: reading them submits the commands so far.) A dispatch of more
                // workgroups than WebGPU runs in one is split: that needs the groups, which the application's bytes give.
                let limit = self.dev.adapter.limits().max_compute_workgroups_per_dimension.min(u64::from(u32::MAX)) as u32;
                let host = buffer.host_bytes(*offset, 12).map(|b| [0, 4, 8].map(|i| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])));
                if host.is_some_and(|g| g.iter().any(|&n| n > limit)) {
                    self.dispatch([0; 3], host.unwrap_or_default());
                    self.flush_writebacks();
                    self.flush_bda();
                    self.flush_texel_writes();
                    self.flush_image_mirrors();
                    return;
                }
                // (Workgroup memory in a buffer: the workgroups are counted first.)
                if self.compute.as_ref().is_some_and(|p| p.workgroup_memory > 0) {
                    if let Some(g) = self.read_words(buffer, *offset, 3) {
                        self.dispatch([0; 3], [g[0], g[1], g[2]]);
                    }
                    return;
                }
                let groups = if self.counts_compute() { self.read_words(buffer, *offset, 3) } else { None };
                if let (Some(gpu), true) = (buffer.gpu(), self.prepare_dispatch()) {
                    if let Some(g) = groups {
                        self.count_compute(u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]) * self.local_invocations());
                    }
                    self.stream.pass_command(Command::DispatchIndirect { buffer: gpu, offset: *offset });
                }
                self.flush_writebacks();
                // (The arena holds the texels of a buffer as it was before: what the texel views wrote is put back after it.)
                self.flush_bda();
                self.flush_texel_writes();
                self.flush_image_mirrors();
            }
            Cmd::CopyBuffer { src, dst, regions } => {
                for r in regions {
                    self.alias_tensors(src, r.srcOffset, r.size, true);
                }
                self.copy_buffer(src, dst, regions);
                for r in regions {
                    self.alias_tensors(dst, r.dstOffset, r.size, false);
                }
            }
            Cmd::CopyTensor { src, dst, regions } => self.copy_tensor(src, dst, regions),
            Cmd::DispatchDataGraph { session } => self.dispatch_data_graph(session),
            Cmd::Checkpoint { marker } => *crate::util::lock(&self.dev.checkpoint) = Some(*marker),
            Cmd::CopyMemoryIndirect { table, offset, stride, count } => self.copy_memory_indirect(table, *offset, *stride, *count),
            Cmd::ConvertCooperativeVectorMatrix { conversions } => self.convert_cooperative_vector_matrices(conversions),
            Cmd::DecompressMemory { regions } => self.decompress_memory(regions),
            Cmd::DecompressMemoryIndirect { table, offset, stride, count_buffer, count_offset, max_count } => {
                self.decompress_memory_indirect(table, *offset, *stride, count_buffer, *count_offset, *max_count)
            }
            Cmd::CopyMemoryToImageIndirect { table, offset, stride, count, dst, subresources } => {
                Self::note_copied_depth(dst, subresources.iter().map(|s| s.aspectMask).chain(subresources.is_empty().then_some(VK_IMAGE_ASPECT_DEPTH_BIT)));
                self.copy_memory_to_image_indirect(table, *offset, *stride, *count, dst, subresources)
            }
            Cmd::CopyBufferToImage { src, dst, regions } => {
                Self::note_copied_depth(dst, regions.iter().map(|r| r.imageSubresource.aspectMask));
                self.linear_in(dst);
                for r in regions {
                    self.range_for_buffer_depths(src, dst, r);
                    self.copy_buffer_to_image(src, dst, r);
                }
                self.linear_out(dst);
                self.discard_copy_writes(dst, regions.iter().map(|r| (r.imageSubresource, [r.imageOffset.x, r.imageOffset.y, r.imageOffset.z], [r.imageExtent.width, r.imageExtent.height, r.imageExtent.depth])));
            }
            Cmd::CopyImageToBuffer { src, dst, regions } => {
                self.linear_in(src);
                for r in regions {
                    self.copy_image_to_buffer(src, dst, r);
                }
            }
            Cmd::CopyImage { src, dst, regions } => {
                Self::note_copied_depth(dst, regions.iter().map(|r| r.dstSubresource.aspectMask));
                self.match_depth_range(src, dst);
                self.linear_in(src);
                self.linear_in(dst);
                for r in regions {
                    // (A color image holds any float: a copy of its texels into a depth aspect, `VK_KHR_maintenance8`.)
                    if !src.info.gpu.has_depth() {
                        self.range_copied_depths(dst, r.dstSubresource.aspectMask, None);
                    }
                    self.copy_image(src, dst, r);
                }
                self.linear_out(dst);
                self.discard_copy_writes(dst, regions.iter().map(|r| (r.dstSubresource, [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z], [r.extent.width, r.extent.height, r.extent.depth])));
            }
            Cmd::BlitImage { src, dst, regions, filter } => {
                Self::note_copied_depth(dst, regions.iter().map(|r| r.dstSubresource.aspectMask));
                self.set_depth_range(src, None);
                self.set_depth_range(dst, None);
                self.linear_in(src);
                self.linear_in(dst);
                for r in regions {
                    self.blit_image(src, dst, r, *filter);
                }
                self.linear_out(dst);
                self.discard_copy_writes(
                    dst,
                    regions.iter().map(|r| {
                        let [a, b] = r.dstOffsets;
                        let low = [a.x.min(b.x), a.y.min(b.y), a.z.min(b.z)];
                        (r.dstSubresource, low, [a.x.abs_diff(b.x), a.y.abs_diff(b.y), a.z.abs_diff(b.z)])
                    }),
                );
            }
            Cmd::ResolveImage { src, dst, regions, mode } => {
                Self::note_copied_depth(dst, regions.iter().map(|r| r.dstSubresource.aspectMask));
                self.set_depth_range(src, None);
                self.set_depth_range(dst, None);
                self.linear_in(src);
                self.linear_in(dst);
                for r in regions {
                    self.resolve_image_native(src, dst, r, mode);
                }
                self.linear_out(dst);
                self.discard_copy_writes(dst, regions.iter().map(|r| (r.dstSubresource, [r.dstOffset.x, r.dstOffset.y, r.dstOffset.z], [r.extent.width, r.extent.height, r.extent.depth])));
            }
            Cmd::ClearColorImage { image, color, ranges } => {
                self.linear_in(image);
                self.clear_color_image(image, color, ranges);
                self.linear_out(image);
                if image.has_unbound_parts() {
                    self.discard_image_writes(image, Some(&Self::range_boxes(image, ranges)));
                }
            }
            Cmd::ClearDepthStencilImage { image, value, ranges } => {
                self.clear_depth_stencil_image(image, value, ranges);
                if image.has_unbound_parts() {
                    self.discard_image_writes(image, Some(&Self::range_boxes(image, ranges)));
                }
            }
            Cmd::ClearAttachments { attachments, rects } => self.clear_attachments(attachments, rects),
            Cmd::FillBuffer { buffer, offset, size, data } => {
                self.fill_buffer(buffer, *offset, *size, *data);
                self.alias_tensors(buffer, *offset, *size, false);
            }
            Cmd::UpdateBuffer { buffer, offset, data } => {
                if buffer.gpu().is_some() {
                    if offset % 4 == 0 && data.len() % 4 == 0 {
                        let mut at = 0;
                        for (gpu, local, n) in buffer.pieces(*offset, data.len() as u64) {
                            self.stream.upload_buffer(gpu, local, &data[at..at + n as usize]);
                            at += n as usize;
                        }
                        buffer.mark_range_written(*offset, data.len() as u64);
                    } else {
                        diag("vkCmdUpdateBuffer needs 4-byte alignment");
                    }
                }
            }
            Cmd::SetEvent { event, value } => event.set.store(*value, std::sync::atomic::Ordering::SeqCst),
            Cmd::Barrier => self.sync_alias_groups(),
            Cmd::BindXfbBuffers { first, buffers } => self.bind_xfb(*first, buffers),
            Cmd::BeginXfb { first_counter, counters } => self.begin_xfb(*first_counter, counters),
            Cmd::EndXfb { first_counter, counters } => self.end_xfb(*first_counter, counters),
            Cmd::DrawByteCount { instance_count, first_instance, counter, counter_offset, counter_value_offset, vertex_stride } => {
                self.draw_byte_count(*instance_count, *first_instance, counter, *counter_offset, *counter_value_offset, *vertex_stride)
            }
            Cmd::BeginQueryIndexed { pool, query, index, flags } => {
                if pool.is_host_counted() {
                    self.begin_host_query(pool, *query, *index);
                } else {
                    self.exec(&Cmd::BeginQuery { pool: pool.clone(), query: *query, flags: *flags }, rest);
                }
            }
            Cmd::EndQueryIndexed { pool, query, .. } => {
                if pool.is_host_counted() {
                    self.end_host_query(pool, *query);
                } else {
                    self.exec(&Cmd::EndQuery { pool: pool.clone(), query: *query }, rest);
                }
            }
            Cmd::BeginQuery { pool, query, .. } if pool.is_performance() => self.perf_queries.push(crate::perf_query::Running::begin(pool, *query, &self.perf)),
            Cmd::EndQuery { pool, query } if pool.is_performance() => {
                if let Some(i) = self.perf_queries.iter().position(|q| q.is(pool, *query)) {
                    self.perf_queries.remove(i).end(&self.perf);
                }
            }
            Cmd::BeginQuery { pool, query, .. } if pool.is_host_counted() => self.begin_host_query(pool, *query, 0),
            Cmd::EndQuery { pool, query } if pool.is_host_counted() => self.end_host_query(pool, *query),
            // A precise occlusion query on a backend whose occlusion queries are booleans (or with the emulation forced) is counted
            // exactly (see `crate::exact_count`); the others take WebGPU's slots (zero / non-zero is a valid answer without the flag).
            Cmd::BeginQuery { pool, query, flags }
                if pool.kind == VK_QUERY_TYPE_OCCLUSION && pool.exact.is_some() && flags & VK_QUERY_CONTROL_PRECISE_BIT != 0 && self.dev.exact_samples_emulated() =>
            {
                self.begin_exact_occlusion(pool, *query);
            }
            Cmd::EndQuery { pool, query } if self.is_exact_occlusion(pool, *query) => {
                self.end_exact_occlusion();
                pool.mark_available(*query, 0);
                // A multiview subpass takes a query for each of its views; the first holds the count of them all.
                for extra in 1..self.subpass_views().map_or(1, |v| v.len() as u32) {
                    pool.mark_zero(*query + extra);
                }
            }
            Cmd::BeginQuery { pool, query, .. } => {
                if pool.set.is_some() && self.stream.render_pass().is_some_and(|d| d.occlusion_query_set.is_some()) {
                    pool.reset(*query, 1);
                    self.open_query = Some((pool.clone(), *query));
                    self.restart_span();
                } else if pool.set.is_some() && self.rp.is_some() && self.stream.render_pass().is_none() && self.pass_query_set.is_some() {
                    // Inside a render pass whose WebGPU pass something ended (a copy, a timestamp, another query's bookkeeping) and
                    // that goes on with its query set: the query counts from when the pass resumes (`resume_pass` starts the slots).
                    pool.reset(*query, 1);
                    self.open_query = Some((pool.clone(), *query));
                } else if pool.set.is_some() && self.rp.is_none() {
                    // A query begun outside a render pass counts in each pass it spans (a slot for each, like a statistics
                    // query's fragments): `begin_subpass` starts the slots.
                    pool.reset(*query, 1);
                    self.open_query = Some((pool.clone(), *query));
                } else {
                    diag("an occlusion query must be begun inside a render pass with a query set, or outside render passes");
                }
            }
            Cmd::EndQuery { pool, query } => {
                if pool.set.is_some() && self.open_query.take().is_some() {
                    // (A pass something ended since the query began ended its slot with it.)
                    self.restart_span();
                    pool.mark_available(*query, 0);
                    // A multiview subpass takes a query for each of its views; the first holds the count of them all.
                    for extra in 1..self.subpass_views().map_or(1, |v| v.len() as u32) {
                        pool.mark_zero(*query + extra);
                    }
                }
            }
            Cmd::ResetQueryPool { pool, first, count } => pool.reset(*first, *count),
            Cmd::WriteTimestamp { pool, query } => self.write_timestamp(pool, *query),
            Cmd::CopyQueryPoolResults { pool, first, count, dst, offset, stride, flags } => {
                self.copy_query_results(pool, *first, *count, dst, *offset, *stride, *flags)
            }
            Cmd::ExecuteCommands(list) => {
                for r in list {
                    self.run_recorded(r);
                }
            }
            Cmd::ExecuteGenerated(g) => {
                let dev = self.dev;
                let cmds = crate::dgc::expand(dev, g, &mut |buffer, offset, n| self.read_words(buffer, offset, n));
                self.run(&cmds);
            }
            Cmd::ExecuteGeneratedNv(g) => {
                let (dev, bound) = (self.dev, self.gfx.clone());
                let cmds = crate::dgc_nv::expand(dev, g, bound, &mut |buffer, offset, n| self.read_words(buffer, offset, n));
                self.run(&cmds);
            }
        }
    }

    /// How the bound pipeline wants a draw cut into draws of their own, so that each sees the writes of the ones before it (coherent
    /// tile image reads, ordered attachment access, fragment shader interlock). None: no cut.
    fn serial_cut(&self, indexed: bool) -> Option<Cut> {
        let Kind::Graphics(g) = &self.gfx.as_ref()?.kind else { return None };
        if !g.serial_prims {
            return None;
        }
        // (A pipeline with tessellation or geometry shaders makes its primitives from the draw's: only the instances are cut.)
        if g.tess.is_some() || g.geom.is_some() || g.mesh.is_some() {
            return Some(Cut::Instances);
        }
        // (Indices that restart a strip are not found without reading them.)
        let restarts = indexed && self.restart_enabled(g);
        Some(match self.effective_topology(g) {
            VK_PRIMITIVE_TOPOLOGY_POINT_LIST => Cut::Primitives { per: 1, step: 1, flips: false },
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST => Cut::Primitives { per: 2, step: 2, flips: false },
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => Cut::Primitives { per: 3, step: 3, flips: false },
            VK_PRIMITIVE_TOPOLOGY_LINE_STRIP if !restarts => Cut::Primitives { per: 2, step: 1, flips: false },
            // (The odd triangles of a strip have the other winding: the draw of one is made with the front face flipped.)
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP if !restarts => Cut::Primitives { per: 3, step: 1, flips: true },
            _ => Cut::Instances,
        })
    }

    /// The pieces `(first, count, flip)` a draw of `count` vertices or indices is cut into by `cut` (the winding of the piece is flipped
    /// when `flip`).
    fn cut_pieces(cut: Cut, count: u32) -> Vec<(u32, u32, bool)> {
        match cut {
            Cut::Instances => vec![(0, count, false)],
            Cut::Primitives { per, step, flips } => (0..)
                .map(|n| (n * step, n))
                .take_while(|&(at, _)| at + per <= count)
                .map(|(at, n)| (at, per, flips && n % 2 == 1))
                .collect(),
        }
    }

    /// Ends the render pass between the draws a draw was cut into (not before the first), so the next one sees what the
    /// one before wrote to storage buffers and images: WebGPU orders those writes between passes, not between draws.
    fn serial_break(&mut self, first: bool) {
        if !first && self.stream.render_pass_open() {
            self.stream.end_pass();
        }
    }

    /// A draw without indices.
    /// Whether indirect draws are made from parameters read on the host: WebGPU takes a first instance from the buffer only with
    /// `indirect-first-instance`, which Vulkan 1.4 requires (`drawIndirectFirstInstance`).
    fn indirect_on_host(&self) -> bool {
        !self.dev.physical.has(gpu::Feature::IndirectFirstInstance)
    }

    fn direct_draw(&mut self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32) {
        if let Some(cut) = self.serial_cut(false).filter(|c| instance_count > 1 || matches!(c, Cut::Primitives { per, .. } if vertex_count > *per)) {
            // (Each instance in turn, each piece of it in turn.)
            let mut first = true;
            for instance in 0..instance_count {
                for (at, count, flip) in Self::cut_pieces(cut, vertex_count) {
                    self.serial_break(std::mem::take(&mut first));
                    self.flip_winding = flip;
                    self.plain_direct_draw(count, 1, first_vertex + at, first_instance + instance);
                }
            }
            self.flip_winding = false;
            return;
        }
        self.plain_direct_draw(vertex_count, instance_count, first_vertex, first_instance);
    }

    fn plain_direct_draw(&mut self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32) {
        // (A tessellated draw of more instances than its passes hold is made as draws of fewer: see `tess_instance_room`.)
        if let Some(room) = self.tess_instance_room(vertex_count).filter(|&r| r > 0 && r < instance_count) {
            diag(&format!("a draw of {instance_count} instances is made as draws of {room} for its intermediate storage"));
            for done in (0..instance_count).step_by(room as usize) {
                self.plain_direct_draw(vertex_count, room.min(instance_count - done), first_vertex, first_instance + done);
            }
            return;
        }
        self.vrange = Some([first_vertex, vertex_count, first_instance, instance_count]);
        self.tess_args = Some(TessArgs { indexed: false, count: vertex_count, instances: instance_count, first_vertex, first_instance, first_index: 0, vertex_offset: 0 });
        self.instance_room = None;
        if !self.forced_cut(false, vertex_count) {
            self.draw(false, |ex, fan| {
                if fan {
                    ex.fan_draw(first_vertex, vertex_count, instance_count, first_instance);
                } else {
                    ex.stream.pass_command(Command::Draw { vertex_count, instance_count, first_vertex, first_instance });
                }
            });
        }
        // (Passes that could not hold the draw drew nothing of it: it is made as draws that fit.)
        let cuts = self.draw_cut(vertex_count, instance_count, false, first_vertex);
        self.draw_pieces(cuts, false, first_vertex, first_vertex as i32, first_instance);
    }

    /// Makes the draws a draw was cut into (`Exec::draw_cut`); `first`: its first vertex or index, `vertex_offset`: what its indices
    /// add (a list of a draw without indices adds its first vertex).
    fn draw_pieces(&mut self, pieces: Vec<Piece>, indexed: bool, first: u32, vertex_offset: i32, first_instance: u32) {
        if pieces.is_empty() {
            return;
        }
        let saved = (self.inputs_counted, self.prim_base, self.forced_list);
        self.inputs_counted = true;
        // (The runs of a list the GPU works out are written when first drawn, once for all the instances.)
        let gpu = self.gpu_list.take();
        let mut written: Vec<(u32, RestartList)> = Vec::new();
        for p in pieces {
            self.prim_base = saved.1 + p.prim;
            let list = match (p.gpu, &gpu) {
                (Some((k0, k1)), Some(gl)) => match written.iter().find(|w| w.0 == k0) {
                    Some(w) => Some(w.1),
                    None => {
                        let Some(l) = self.gpu_list_run(gl, k0, k1) else { continue };
                        written.push((k0, l));
                        Some(l)
                    }
                },
                _ => p.list,
            };
            match list {
                Some(list) => {
                    self.forced_list = Some(list);
                    self.plain_indexed_draw(list.count, 1, 0, vertex_offset, first_instance + p.done);
                }
                None if indexed => self.plain_indexed_draw(p.count, p.instances, first + p.at, vertex_offset, first_instance + p.done),
                None => self.plain_direct_draw(p.count, p.instances, first + p.at, first_instance + p.done),
            }
            self.forced_list = saved.2;
        }
        (self.inputs_counted, self.prim_base) = (saved.0, saved.1);
    }

    /// The draws a draw of `count` vertices (or indices, from `first`) and `instances` instances is made again as when its passes found
    /// it needs more intermediate storage than a buffer binding holds (`instance_room`): runs of the instances that fit; or, when one
    /// instance is more than a binding holds, runs of the whole primitives that fit, for each instance -- of the draw itself where its
    /// topology is cut so (see `Exec::cut_shape`), else of the list it is made of (a fan, indices that restart: see
    /// `Exec::draw_as_list`). Each run numbers its primitives on from the draw's (`prim_base`). Empty: the draw was made (or cannot be
    /// cut). (Primitive IDs and transform feedback keep their order: the pieces are drawn in the draw's order. Statistics count the
    /// draw once: see `inputs_counted`.)
    fn draw_cut(&mut self, count: u32, instances: u32, indexed: bool, first: u32) -> Vec<Piece> {
        let Some((room, vertices)) = self.instance_room.take() else { return Vec::new() };
        if room > 0 && room < instances {
            diag(&format!("a draw of {instances} instances is made as draws of {room} for its intermediate storage"));
            return (0..instances).step_by(room as usize).map(|done| Piece { at: 0, count, done, instances: room.min(instances - done), prim: 0, list: None, gpu: None }).collect();
        }
        if room > 0 {
            return Vec::new();
        }
        let fail = |why: &str| {
            diag(&format!("a draw of {count} vertices needs more intermediate storage than a buffer can bind, and cannot be cut into draws that fit ({why}; room for {vertices} vertices)"));
            Vec::new()
        };
        // (The list has more vertices than the draw where the draw's primitives share them: the room is in proportion.)
        let list_room = |len: u32| (u64::from(len) * u64::from(vertices) / u64::from(count.max(1))).min(u64::from(u32::MAX)) as u32;
        let pieces: Vec<Piece> = if let Some(list) = self.forced_list {
            // (Of a list: a piece of one is cut again.)
            let per = self.list_per(list.topology);
            shape_pieces((per, per, 1), list.count, list_room(list.count))
                .into_iter()
                .map(|(at, n)| Piece { at: 0, count: n, done: 0, instances: 1, prim: at / per, list: Some(RestartList { offset: list.offset + u64::from(at) * 4, count: n, ..list }), gpu: None })
                .collect()
        } else if let Some(shape) = self.cut_shape(indexed) {
            shape_pieces(shape, count, vertices).into_iter().map(|(at, n)| Piece { at, count: n, done: 0, instances: 1, prim: at / shape.1, list: None, gpu: None }).collect()
        } else if let Some((list, topology, per)) = self.host_list_of_draw(indexed, first, count) {
            // (Each run in a buffer of its own: one a binding holds.)
            shape_pieces((per, per, 1), list.len() as u32, list_room(list.len() as u32))
                .into_iter()
                .map(|(at, n)| {
                    let data: Vec<u8> = list[at as usize..(at + n) as usize].iter().flat_map(|v| v.to_le_bytes()).collect();
                    let (buffer, offset) = self.stage_data(&data, buffer_usage::INDEX | buffer_usage::STORAGE);
                    Piece { at: 0, count: n, done: 0, instances: 1, prim: at / per, list: Some(RestartList { topology, buffer, offset, count: n }), gpu: None }
                })
                .collect()
        } else if indexed {
            // (Indices the GPU wrote: the GPU works out the list.)
            let Some(gl) = self.gpu_list(first, count) else { return fail("its list cannot be worked out") };
            let room = list_room(gl.total.saturating_mul(gl.per));
            let limits = self.dev.adapter.limits();
            let bind = (limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) / 4 / u64::from(gl.per)).min(u64::from(u32::MAX)) as u32;
            let step = (room / gl.per).min(bind).max(1);
            let pieces: Vec<Piece> = (0..gl.total)
                .step_by(step as usize)
                .map(|k0| {
                    let k1 = (k0 + step).min(gl.total);
                    Piece { at: 0, count: (k1 - k0) * gl.per, done: 0, instances: 1, prim: k0, list: None, gpu: Some((k0, k1)) }
                })
                .collect();
            if pieces.len() >= 2 {
                self.gpu_list = Some(gl);
            }
            pieces
        } else {
            return fail("its topology has no list");
        };
        if pieces.len() < 2 {
            return fail("one primitive is more than a binding holds");
        }
        diag(&format!("a draw of {count} vertices is made as {} draws of runs of its primitives for its intermediate storage", pieces.len()));
        (0..instances).flat_map(|i| pieces.iter().map(move |p| Piece { done: i, ..*p })).collect()
    }

    /// For tests (`VK_TWILIGHT_FORCE_CUT=1`): a draw of `count` vertices or indices that is cut as the list it is made of (a fan, indices
    /// that restart) is cut so whatever its size, in runs of half its vertices: the draw in hand is not made (its input is counted),
    /// `draw_cut` makes it.
    fn forced_cut(&mut self, indexed: bool, count: u32) -> bool {
        static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*FORCE.get_or_init(|| std::env::var_os("VK_TWILIGHT_FORCE_CUT").is_some_and(|v| v == "1")) {
            return false;
        }
        if self.forced_list.is_some() || count < 6 || self.cut_shape(indexed).is_some() {
            return false;
        }
        let Some(pipe) = self.gfx.clone() else { return false };
        let (Kind::Graphics(g), Some(a)) = (&pipe.kind, self.tess_args) else { return false };
        if g.mesh.is_some() || crate::restart::list_of(self.effective_topology(g)).is_none() {
            return false;
        }
        self.count_input(g, &a);
        self.instance_room = Some((0, count / 2));
        true
    }

    /// The list a draw of the bound pipeline is made of, worked out on the host (`Exec::draw_as_list`): `None` when its indices are
    /// not in host-written memory (or `VK_TWILIGHT_GPU_LIST=1` has the GPU work out the lists of indexed draws, for tests).
    fn host_list_of_draw(&self, indexed: bool, first: u32, count: u32) -> Option<(Vec<u32>, VkPrimitiveTopology, u32)> {
        static GPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if indexed && *GPU.get_or_init(|| std::env::var_os("VK_TWILIGHT_GPU_LIST").is_some_and(|v| v == "1")) {
            return None;
        }
        let pipe = self.gfx.clone()?;
        let Kind::Graphics(g) = &pipe.kind else { return None };
        self.draw_as_list(g, indexed, if indexed { first } else { 0 }, count).filter(|l| !l.0.is_empty())
    }

    /// The vertices of a primitive of a list of `topology` drawn with the bound pipeline.
    fn list_per(&self, topology: VkPrimitiveTopology) -> u32 {
        match topology {
            VK_PRIMITIVE_TOPOLOGY_POINT_LIST => 1,
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST => 2,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => 3,
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => 4,
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => 6,
            _ => match self.gfx.as_ref().map(|p| &p.kind) {
                Some(Kind::Graphics(g)) => g.tess.as_ref().map_or(1, |t| if t.dynamic_patch_points { self.patch_points } else { t.patch_points }).max(1),
                _ => 1,
            },
        }
    }

    /// How a draw of the bound pipeline is cut into draws of runs of its primitives that draw the same: `(vertices of a primitive,
    /// vertices from one primitive to the next, primitives of a run a multiple of)` (runs of a strip overlap; a run of triangles of a
    /// strip keeps an even count, so the next one starts with the winding of the first). None: the draw is cut as the list it is made
    /// of -- a fan (each run would have a hub of its own), indices that may restart a strip (they are found by reading them).
    fn cut_shape(&self, indexed: bool) -> Option<(u32, u32, u32)> {
        let Kind::Graphics(g) = &self.gfx.as_ref()?.kind else { return None };
        if g.mesh.is_some() {
            return None;
        }
        let strip = |shape| (!(indexed && self.restart_enabled(g))).then_some(shape);
        match self.effective_topology(g) {
            VK_PRIMITIVE_TOPOLOGY_POINT_LIST => Some((1, 1, 1)),
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST => Some((2, 2, 1)),
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => Some((3, 3, 1)),
            VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY => Some((4, 4, 1)),
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY => Some((6, 6, 1)),
            VK_PRIMITIVE_TOPOLOGY_LINE_STRIP => strip((2, 1, 1)),
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => strip((3, 1, 2)),
            VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY => strip((4, 1, 1)),
            VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY => strip((6, 2, 2)),
            VK_PRIMITIVE_TOPOLOGY_PATCH_LIST => {
                let t = g.tess.as_ref()?;
                let points = if t.dynamic_patch_points { self.patch_points } else { t.patch_points };
                (points > 0).then_some((points, points, 1))
            }
            _ => None,
        }
    }

    /// Records that the passes of the draw in hand need `bytes` of intermediate storage for its `instances` instances of `count`
    /// vertices, more than a buffer binding holds: the draw draws nothing, and is made again as draws that fit (`Exec::draw_cut`).
    pub(super) fn draw_too_big(&mut self, bytes: u64, count: u32, instances: u32) {
        // (The vertices of an instance that fit are halved: what the passes hold is not quite in proportion to the vertices. A
        // piece still too big is cut again.)
        let limits = self.dev.adapter.limits();
        let limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let per_instance = bytes.div_ceil(u64::from(instances.max(1))).max(1);
        let room = (limit / per_instance).min(u64::from(u32::MAX)) as u32;
        let vertices = (u128::from(count) * u128::from(limit) / u128::from(per_instance) / 2).min(u128::from(u32::MAX)) as u32;
        self.instance_room = Some((room, vertices));
    }

    /// `vkCmdBeginConditionalRenderingEXT`: the condition (a 32-bit value the GPU may write earlier in this very command
    /// buffer) is read on the GPU, by a compute step recorded here, into a predicate; the commands the block affects run under a
    /// gate of it (`gpu::Gate`: their draws and dispatches become indirect ones with zero counts when the condition fails). Nothing
    /// waits. (`VK_TWILIGHT_COND_HOST=1`: the value is read back on the host instead, waiting for the GPU, as before.)
    fn begin_conditional(&mut self, buffer: &Arc<Buffer>, offset: u64, inverted: bool) {
        self.end_conditional();
        static HOST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *HOST.get_or_init(|| std::env::var_os("VK_TWILIGHT_COND_HOST").is_some_and(|v| v == "1")) {
            self.cond_skip = !self.conditional_passes(buffer, offset, inverted);
            return;
        }
        let Some((src, at)) = buffer.locate(offset, 4) else { return };
        let adapter = self.dev.adapter.clone();
        let pipelines = *self.dev.gate_pipelines.get_or_init(|| gpu::GatePipelines::new(adapter.as_ref()));
        let pred = adapter.create_buffer(&gpu::BufferDesc { label: "vk conditional predicate", size: gpu::PREDICATE_BYTES, usage: gpu::PREDICATE_USAGE });
        // (The step runs outside any pass: the open render pass goes on after it.)
        let resume = self.stream.render_pass_open();
        let flags = gpu::PRED_INIT | if inverted { gpu::PRED_INVERTED } else { 0 };
        self.stream.record_predicate(&pipelines, pred, src, &[at], flags);
        if resume {
            self.resume_pass();
        }
        let first_instance = adapter.features().has(gpu::Feature::IndirectFirstInstance);
        self.cond = Some(gpu::Gate { pred, pipelines, draws: true, dispatches: true, first_instance });
    }

    /// `vkCmdEndConditionalRenderingEXT` (and the end of a block a command buffer left open).
    fn end_conditional(&mut self) {
        self.cond_skip = false;
        if let Some(g) = self.cond.take() {
            self.stream.release_after_submit(gpu::Resource::Buffer(g.pred));
        }
    }

    /// [`Self::exec`] of `c`, under the gate of the active conditional rendering block when `c` is a command it affects:
    /// draws, dispatches and clears of attachments (VK_EXT_conditional_rendering; copies, barriers, queries and the like are
    /// not). Commands of secondary command buffers executed in the block are affected too (inherited conditional rendering).
    fn exec_conditional(&mut self, c: &Cmd, rest: &[Cmd]) {
        let Some(g) = self.cond.filter(|_| conditional_affects(c)) else { return self.exec(c, rest) };
        let saved = self.stream.gate_arm(Some(g));
        self.exec(c, rest);
        self.stream.gate_arm(saved);
    }

    /// Whether the condition of `vkCmdBeginConditionalRenderingEXT` lets the commands up to its end run, read on the host. The
    /// GPU may have written the value earlier in this very submission, so the commands recorded so far run and the value is read.
    fn conditional_passes(&mut self, buffer: &Arc<Buffer>, offset: u64, inverted: bool) -> bool {
        let Some((gpu, at)) = buffer.locate(offset, 4) else { return true };
        let resume = self.flush_stream();
        let a = &self.dev.adapter;
        let rb = a.readback(&ReadSource::Buffer { buffer: gpu, offset: at, size: 4 });
        a.wait(rb.future, u64::MAX);
        let value = a.take_readback(rb.id).and_then(|d| d.get(..4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))).unwrap_or(1);
        a.release_future(rb.future);
        if resume {
            self.resume_pass();
        }
        (value != 0) != inverted
    }

    /// Submits the commands recorded so far, so the GPU has run them when the host reads what they wrote. Returns whether
    /// a render pass was open: the caller resumes it (after the reads, which need no pass).
    /// Submits what is recorded so far, in the middle of a command (to read back what its first passes made, ...): the scratch and
    /// temporary buffers the command was given stay its own until the next submit, as the rest of the command may bind them again
    /// (see `gpu::CommandStream::flush_holding_transients`). `true` when a render pass was open (the caller resumes it).
    fn flush_stream(&mut self) -> bool {
        self.flush_stream_holding(true)
    }

    /// [`Exec::flush_stream`] between two commands, where nothing recorded holds on to the scratch buffers: they are recycled.
    fn flush_stream_between_commands(&mut self) -> bool {
        self.flush_stream_holding(false)
    }

    fn flush_stream_holding(&mut self, hold: bool) -> bool {
        let resume = self.rp.as_ref().is_some_and(|a| a.started);
        // A batch's mapped memory was compared before it ran (`queue::execute_batch`, which gives the scope): the application
        // may not write what a submitted batch reads until it completes (no host event is waited for within one), so a part of
        // the batch submitted on the way has nothing new to upload.
        // (`VK_TWILIGHT_FLUSH_HOST_SYNC=1`: every part compares them again, as before; for comparisons.)
        static AGAIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let again = *AGAIN.get_or_init(|| std::env::var_os("VK_TWILIGHT_FLUSH_HOST_SYNC").is_some_and(|v| v == "1"));
        if self.host_scope.is_none() || again {
            self.dev.sync_host_writes(self.stream);
        }
        times::note_submit(self.stream);
        if hold {
            self.stream.flush_holding_transients();
        } else {
            self.stream.flush();
        }
        // The submission reset the stream's arena (the state slot cached for the draws lives there) and the pass.
        self.slot = None;
        self.group_memo.clear();
        self.repeat = None;
        self.templates.bump();
        self.applied = Applied::default();
        resume
    }

    /// `vkCmdWriteTimestamp`: the time when the work before it is done. WebGPU writes a timestamp only at the beginning or end of a
    /// pass, so the GPU's clock is written between passes (an empty compute pass that writes it at its beginning), then resolved into
    /// the pool's buffer. In a render pass the timestamp is written when the pass ends, with the resolves of its occlusion queries
    /// (the pass's epilogue): later than the draws before it finish, which Vulkan allows (a timestamp is only no earlier than the
    /// work before it), and what Vulkan on Metal does too. Ending the pass there instead, and going on in a new one that loads its attachments, cost a store and
    /// a load of every attachment for each timer a program has in a pass: on a tiling GPU (Apple's) at a high resolution, most
    /// of the frame. Timestamps with nothing recorded between them share one written value (one is resolved into the others'
    /// places). Without GPU timestamps the commands so far are submitted with a future of their
    /// completion (`onSubmittedWorkDone`), and the timestamp is the time the host sees that future complete
    /// (`QueryPool::mark_host_pending`): nothing waits, the query becomes available once the GPU got there. (Before, the host waited
    /// for the GPU at every timestamp, which stalled the GPU as many times a frame as a program has timers.)
    fn write_timestamp(&mut self, pool: &Arc<QueryPool>, query: u32) {
        if query >= pool.count {
            return;
        }
        // (In a multiview subpass the timestamp takes a query for each view: the first has the time, the others zero.)
        for extra in 1..self.subpass_views().map_or(1, |v| v.len() as u32) {
            pool.mark_zero(query + extra);
        }
        if let (true, Some(set), Some(dst)) = (pool.writes_gpu_timestamps(), pool.set, pool.resolve) {
            let dst_offset = query as u64 * RESOLVE_STRIDE;
            if self.stream.render_pass_open() {
                // At the end of the pass: with a timestamp of the same set written there already, its value.
                let written = self.epilogue.iter().find_map(|c| match c {
                    Command::WriteTimestamp { set: s, index } if *s == set => Some(*index),
                    _ => None,
                });
                if written.is_none() {
                    self.epilogue.push(Command::WriteTimestamp { set, index: query });
                }
                self.epilogue.push(Command::ResolveQuerySet { set, first: written.unwrap_or(query), count: 1, dst, dst_offset });
                self.stream.set_pass_epilogue(self.epilogue.clone());
            } else {
                // Right after another timestamp of the set (nothing recorded since): its value.
                let written = match self.stream.last_command() {
                    Some(Command::ResolveQuerySet { set: s, first, .. }) if *s == set => Some(*first),
                    _ => None,
                };
                if written.is_none() {
                    self.stream.command(Command::WriteTimestamp { set, index: query });
                }
                self.stream.command(Command::ResolveQuerySet { set, first: written.unwrap_or(query), count: 1, dst, dst_offset });
            }
            pool.mark_gpu_written(query);
            if !self.timestamp_pools.iter().any(|p| Arc::ptr_eq(p, pool)) {
                self.timestamp_pools.push(pool.clone());
            }
            return;
        }
        let resume = self.flush_stream();
        pool.mark_host_pending(query, self.dev.adapter.on_submitted_work_done());
        if resume {
            self.resume_pass();
        }
    }

    fn run_recorded(&mut self, r: &Arc<Recorded>) {
        self.run(&r.cmds);
    }

    // -----------------------------------------------------------------------------------------------------------
    // Render passes
    // -----------------------------------------------------------------------------------------------------------

    /// The occlusion query pool a render pass starting after `rest[..]` uses (the first one begun before its end).
    fn query_set_in(rest: &[Cmd]) -> Option<QuerySetId> {
        for c in rest {
            match c {
                Cmd::BeginQuery { pool, .. } if pool.set.is_some() => return pool.set,
                Cmd::NextSubpass | Cmd::EndRenderPass => return None,
                Cmd::ExecuteCommands(list) => {
                    for r in list {
                        if let Some(s) = Self::query_set_in(&r.cmds) {
                            return Some(s);
                        }
                    }
                }
                _ => {}
            }
        }
        None
    }

    fn subpass_desc(&self, rest: &[Cmd]) -> Option<RenderPassDesc> {
        let a = self.rp.as_ref()?;
        let rp = &a.rp;
        let s = a.subpass;
        let sp = rp.subpasses.get(s)?;
        let clear_of = |idx: usize| a.clears.get(idx).copied().unwrap_or_else(zero_clear);
        let view = |idx: usize| a.views.get(idx);
        // The attachments' layer (a view of fewer layers than the framebuffer has repeats its last).
        let layer_of = |v: &ImageView| a.layer.min(v.shown_layers().1.saturating_sub(1));
        // The sample the pass draws (the single-sampled attachments of the subpass have none).
        let sample_of = |v: &ImageView| a.sample.min(v.image.samples.saturating_sub(1));
        // The color targets are laid out by fragment output location (see `ActiveRp::locations`).
        // (A subpass with more color attachments than a pass has targets is drawn in groups of them: this pass has the ones of
        // its group, at the targets counted from the group's first.)
        let nslots = (0..sp.colors.len()).filter_map(|i| crate::pipeline::Targets::slot_in(&a.locations, i)).map(|s| s + 1).max().unwrap_or(0);
        let width = crate::pipeline::target_width(self.dev);
        let groups = self.subpass_groups();
        let mut color: Vec<Option<ColorAttachment>> = (0..nslots.saturating_sub(a.group as usize * width).min(width)).map(|_| None).collect();
        for (i, r) in sp.colors.iter().enumerate() {
            let (Some(idx), Some(slot)) = (r.used(), crate::pipeline::Targets::slot_in(&a.locations, i)) else { continue };
            let Some(slot) = self.group_target(slot) else { continue };
            let att = &rp.attachments[idx];
            let first = !a.started && rp.first_use[idx] as usize == s;
            let last = rp.last_use[idx] as usize == s;
            let v = view(idx)?;
            let target = v.attachment_sample(layer_of(v), sample_of(v))?;
            // SAFETY: a clear value for a color attachment holds a color.
            let cv = texture_clear(unsafe { &clear_of(idx).color }, &att.info);
            // (What the subpass resolves is resolved by draws when it ends: see `finish_subpass`.)
            color[slot] = Some(ColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: v.depth_slice(layer_of(v)),
                load: load_op(att.load_op, cv, first, att.initial_layout != VK_IMAGE_LAYOUT_UNDEFINED),
                store: store_op(att.store_op, last),
            });
        }
        let depth_stencil = match sp.depth.and_then(|r| r.used()) {
            Some(idx) => {
                let att = &rp.attachments[idx];
                let first = !a.started && rp.first_use[idx] as usize == s;
                let last = rp.last_use[idx] as usize == s;
                let v = view(idx)?;
                // SAFETY: a clear value for a depth/stencil attachment holds a depth/stencil value.
                let ds = unsafe { clear_of(idx).depthStencil };
                let g = att.info.gpu;
                // (What the subpass resolves is read by the draws that follow it: it is stored whatever the attachment says. The
                // passes of the groups of a subpass share its depth and stencil: each leaves them for the next.)
                let resolved = sp.depth_resolve.is_some() || groups.len() > 1;
                Some(DepthStencilAttachment {
                    view: v.attachment_sample(layer_of(v), sample_of(v))?,
                    depth: g.has_depth().then(|| (load_op(att.load_op, ds.depth, first, att.initial_layout != VK_IMAGE_LAYOUT_UNDEFINED), store_op(att.store_op, last) || resolved)),
                    stencil: g.has_stencil().then(|| (load_op(att.stencil_load_op, ds.stencil, first, att.initial_layout != VK_IMAGE_LAYOUT_UNDEFINED), store_op(att.stencil_store_op, last) || resolved)),
                    depth_read_only: false,
                    stencil_read_only: false,
                })
            }
            None => None,
        };
        if depth_stencil.is_none() && color.iter().all(Option::is_none) {
            color = vec![Some(ColorAttachment {
                view: self.dummy_attachment(),
                resolve_target: None,
                depth_slice: None,
                load: LoadOp::Clear([0.0; 4]),
                store: false,
            })];
        }
        // (An occlusion query the pass begins goes before the statistics query that spans it.)
        // (A statistics query spans the most: the others that count meanwhile read the slots of its set.)
        // (The draws of the group that is drawn last are the ones that are counted: the others only test.)
        let occlusion_query_set = Some(()).filter(|_| a.group == groups[0]).and_then(|()| self
            .stats_fragments
            .as_ref()
            .and_then(|(pool, _)| pool.set)
            .or_else(|| self.open_query.as_ref().and_then(|(pool, _)| pool.set))
            .or_else(|| Self::query_set_in(rest)));
        Some(RenderPassDesc { color, depth_stencil, occlusion_query_set })
    }

    fn apply_dyn(&mut self, c: &DynCmd) {
        let d = &mut self.dynamic;
        match c {
            DynCmd::LogicOp(op) => d.logic_op = Some(*op),
            DynCmd::LogicOpEnable(e) => d.logic_enable = Some(*e),
            DynCmd::DepthClampEnable(e) => d.depth_clamp = Some(*e),
            DynCmd::DepthClipEnable(e) => d.depth_clip = Some(*e),
            DynCmd::PolygonMode(m) => d.polygon = Some(*m),
            DynCmd::RasterizationSamples(n) => d.samples = Some(*n),
            DynCmd::SampleMask(m) => d.sample_mask = Some(*m),
            DynCmd::AlphaToCoverageEnable(e) => d.alpha_to_coverage = Some(*e),
            DynCmd::AlphaToOneEnable(e) => d.alpha_to_one = Some(*e),
            DynCmd::CoverageToColorEnable(e) => d.coverage_to_color = Some(*e),
            DynCmd::CoverageToColorLocation(l) => d.coverage_location = Some(*l),
            DynCmd::ColorBlendEnable { first, values } => put_from(&mut d.blend_enable, *first, values.iter().copied()),
            DynCmd::ColorBlendEquation { first, values } => {
                put_from(&mut d.blend_eq, *first, values.iter().copied());
                // (The operations of an attachment are one state, which the later of the two commands sets: an advanced operation
                // that an equation follows is replaced by the equation's, and the default state of a shader object test names one.)
                for (at, e) in (*first as usize..).zip(values) {
                    if let Some(Some(a)) = d.blend_advanced.get_mut(at) {
                        a.advancedBlendOp = e.colorBlendOp;
                    }
                }
            }
            DynCmd::ColorWriteMask { first, values } => put_from(&mut d.write_mask, *first, values.iter().copied()),
            DynCmd::ColorWriteEnable(values) => d.write_enable = values.clone(),
            DynCmd::ProvokingVertexMode(m) => d.provoking = Some(*m),
            DynCmd::RasterizationStream(n) => d.raster_stream = Some(*n),
            DynCmd::ConservativeRasterizationMode(m) => d.conservative = Some(*m),
            DynCmd::ExtraPrimitiveOverestimationSize(v) => d.overestimation = Some(*v),
            DynCmd::SampleLocationsEnable(e) => d.sample_locations_enable = Some(*e),
            DynCmd::SampleLocations(l) => d.sample_locations = Some(l.clone()),
            DynCmd::ColorBlendAdvanced { first, values } => put_from(&mut d.blend_advanced, *first, values.iter().copied()),
            DynCmd::LineRasterizationMode(m) => d.line_mode = Some(*m),
            DynCmd::LineStippleEnable(e) => d.stipple_enable = Some(*e),
            DynCmd::DepthClipNegativeOneToOne(e) => d.clip_neg_one = Some(*e),
            DynCmd::DepthClampRange(r) => d.clamp_range = Some(*r),
            DynCmd::DepthBounds(min, max) => d.bounds = Some((*min, *max)),
            DynCmd::DepthBoundsTestEnable(e) => d.bounds_enable = Some(*e),
            DynCmd::DiscardRectangle { first, rects } => put_from(&mut d.discard_rects, *first, rects.iter().copied()),
            DynCmd::DiscardRectangleEnable(e) => d.discard_enable = Some(*e),
            DynCmd::DiscardRectangleMode(m) => d.discard_mode = Some(*m),
            DynCmd::ViewportSwizzle { first, words } => put_from(&mut d.viewport_swizzles, *first, words.iter().copied()),
            DynCmd::ViewportWScaling { first, scalings } => put_from(&mut d.w_scalings, *first, scalings.iter().copied()),
            DynCmd::ViewportWScalingEnable(e) => d.w_scaling_enable = Some(*e),
            DynCmd::ExclusiveScissor { first, rects } => put_from(&mut d.exclusive_scissors, *first, rects.iter().copied()),
            DynCmd::ExclusiveScissorEnable { first, enables } => put_from(&mut d.exclusive_enables, *first, enables.iter().copied()),
            DynCmd::FragmentShadingRate(r) => d.fragment_rate = Some(*r),
            DynCmd::VertexInput(vi) => {
                d.vertex_input = Some(vi.clone());
                d.vi_serial += 1;
                for b in &vi.bindings {
                    let at = b.binding as usize;
                    if self.vstrides.len() <= at {
                        self.vstrides.resize(at + 1, 0);
                    }
                    self.vstrides[at] = b.stride;
                }
            }
        }
    }

    /// The blend state of each color target of a draw of `g`: the pipeline's, with the blend states and write masks
    /// the command buffer set for the parts the pipeline leaves dynamic.
    fn effective_blends(&self, g: &crate::pipeline::Graphics) -> Vec<Option<TargetBlend>> {
        let d = &self.dynamic;
        g.static_targets
            .iter()
            .enumerate()
            .map(|(slot, t)| {
                // The dynamic state is set per color attachment, the targets are laid out by output location.
                let i = g.slot_attachment.get(slot).copied().unwrap_or(slot);
                t.as_ref().map(|t| {
                    let mut enable = if g.dynamic.color_blend_enable { d.blend_enable.get(i).copied().flatten().unwrap_or(t.enable) } else { t.enable };
                    let mut equation = if g.dynamic.color_blend_equation { d.blend_eq.get(i).copied().flatten().unwrap_or(t.equation) } else { t.equation };
                    // (`vkCmdSetColorBlendAdvancedEXT` names an advanced operation: the fragment shader blends, the target does not.)
                    if let Some(a) = d.blend_advanced.get(i).copied().flatten().filter(|a| g.dynamic.color_blend_advanced && crate::pipeline::is_advanced_op(a.advancedBlendOp)) {
                        equation.colorBlendOp = a.advancedBlendOp;
                        equation.alphaBlendOp = a.advancedBlendOp;
                    }
                    // An enabled logical operation replaces blending, also on the targets it does not apply to.
                    if self.logic_op_now(g).is_some() {
                        enable = false;
                    }
                    let mut mask = if g.dynamic.color_write_mask { d.write_mask.get(i).copied().flatten().unwrap_or(t.write_mask) } else { t.write_mask };
                    let enabled = if g.dynamic.color_write_enable { d.write_enable.get(i).copied().unwrap_or(true) } else { t.write_enable };
                    if !enabled {
                        mask = 0;
                    }
                    TargetBlend { target: *t, enable, equation, mask }
                })
            })
            .collect()
    }

    /// The color targets of a draw of `g` (see [`Exec::effective_blends`]).
    fn effective_targets(&self, g: &crate::pipeline::Graphics) -> Arc<[Option<gpu::ColorTargetState>]> {
        self.effective_blends(g).iter().map(|b| b.as_ref().map(TargetBlend::state)).collect()
    }

    /// The logical operation the next draw of `g` applies to the targets of the formats it applies to, if it is on.
    fn logic_op_now(&self, g: &crate::pipeline::Graphics) -> Option<VkLogicOp> {
        if !self.dev.enabled.has_feature("logicOp") {
            return None;
        }
        let d = &self.dynamic;
        let on = if g.dynamic.logic_op_enable { d.logic_enable.unwrap_or(false) } else { g.static_logic.is_some() };
        let op = if g.dynamic.logic_op { d.logic_op.unwrap_or(VK_LOGIC_OP_COPY) } else { g.static_logic_op };
        on.then_some(op)
    }

    /// The vertex slots of a draw of `pipe`: its own, or the ones its dynamic vertex input makes.
    fn effective_vertex_layout(&mut self, pipe: &Arc<Pipeline>, g: &crate::pipeline::Graphics) -> Arc<crate::pipeline::VertexLayout> {
        if !g.dynamic.vertex_input {
            return g.vertex.clone();
        }
        let Some(vi) = self.dynamic.vertex_input.as_ref() else { return g.vertex.clone() };
        if let Some((serial, id, l)) = &self.vl_cache {
            if *serial == self.dynamic.vi_serial && *id == pipe.id {
                return l.clone();
            }
        }
        match crate::pipeline::VertexLayout::with_defaults(&g.vs_inputs, &g.vs_input_kinds, &vi.bindings, &vi.attributes, g.dynamic.vertex_stride) {
            Ok(l) => {
                let l = Arc::new(l);
                self.vl_cache = Some((self.dynamic.vi_serial, pipe.id, l.clone()));
                l
            }
            Err(_) => g.vertex.clone(),
        }
    }

    /// The decoded copies of the vertex bindings with attributes in formats WebGPU cannot fetch (by WebGPU slot): compute
    /// passes decode what the draw fetches, so the open render pass ends (the draw resumes it).
    fn decode_vertices(&mut self, vl: &crate::pipeline::VertexLayout, g: &crate::pipeline::Graphics, range: Option<[u32; 4]>) -> Vec<Option<BufferId>> {
        let mut out: Vec<Option<BufferId>> = vec![None; vl.convert.len()];
        if vl.convert.iter().all(|c| c.is_none()) {
            return out;
        }
        self.stream.end_pass();
        for (slot, c) in vl.convert.iter().enumerate() {
            let Some(c) = c else { continue };
            let vb = vl.bindings[slot] as usize;
            let Some(Some((buf, off))) = self.vbufs.get(vb).cloned() else { continue };
            let stride = if g.dynamic.vertex_stride { self.vstrides.get(vb).copied().unwrap_or(0) } else { c.stride };
            let fetched = range.map(|[fv, nv, fi, ni]| if vl.buffers[slot].step_instance { (fi, ni) } else { (fv, nv) });
            out[slot] = crate::transfer::convert_vertices(self.dev, self.stream, &buf, off, c, stride, fetched);
        }
        out
    }

    /// Ends the active subpass: resolves what it resolves, and gives the attachments it rendered with several samples back.
    fn finish_subpass(&mut self) {
        self.leave_native();
        // (The attachments are whole again before what the subpass resolves is: the stand-ins of the single-sampled ones are the
        // attachments the fits stood in for.)
        self.leave_fit();
        self.resolve_subpass();
        let mut stand_ins = Vec::new();
        if let Some(a) = self.rp.as_mut() {
            for s in std::mem::take(&mut a.single) {
                a.views[s.idx] = s.orig;
                stand_ins.push(s.ms.image.clone());
            }
        }
        // (The resolves and the draws that named the stand-ins are not submitted yet.)
        for image in stand_ins {
            image.release_with(self.stream);
        }
    }

    /// Resolves what the current subpass resolves into formats a render pass cannot resolve itself, by draws after it.
    fn resolve_subpass(&mut self) {
        let Some(a) = self.rp.as_ref() else { return };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return };
        // The color resolves: the source, the target, whether the first sample is the resolved one and whether the stored values of an
        // sRGB format are averaged as they are.
        let mut jobs: Vec<(Arc<ImageView>, Arc<ImageView>, bool, bool)> = Vec::new();
        for (i, r) in sp.resolves.iter().enumerate() {
            let (Some(ri), Some(ci)) = (r.used(), sp.colors.get(i).and_then(|c| c.used())) else { continue };
            if let (Some(src), Some(dst)) = (a.views.get(ci), a.views.get(ri)) {
                let zero = sp.resolve_modes.get(i) == Some(&VK_RESOLVE_MODE_SAMPLE_ZERO_BIT);
                jobs.push((src.clone(), dst.clone(), zero, a.rp.attachments[ri].skip_transfer));
            }
        }
        // The depth/stencil attachment the subpass resolves, with the reduction of each aspect.
        let mut depth_job = sp.depth_resolve.and_then(|dr| {
            let (src, dst) = (a.views.get(sp.depth.and_then(|d| d.used())?)?, a.views.get(dr.attachment.used()?)?);
            Some((src.clone(), dst.clone(), crate::resolve::Reduce::of(dr.depth), crate::resolve::Reduce::of(dr.stencil)))
        });
        // The single-sampled attachments the subpass rendered with several samples resolve into themselves, in the mode the
        // subpass says (a color attachment's own, else the average of a float format; an integer one takes the first sample).
        for single in &a.single {
            for (i, r) in sp.colors.iter().enumerate().filter(|(_, r)| r.used() == Some(single.idx)) {
                let _ = r;
                let zero = sp.single_modes.colors.get(i) == Some(&VK_RESOLVE_MODE_SAMPLE_ZERO_BIT);
                jobs.push((single.ms.clone(), single.orig.clone(), zero, false));
            }
            if sp.depth.and_then(|d| d.used()) == Some(single.idx) {
                depth_job = Some((single.ms.clone(), single.orig.clone(), crate::resolve::Reduce::of(sp.single_modes.depth), crate::resolve::Reduce::of(sp.single_modes.stencil)));
            }
        }
        // A resolve attachment's clear load op clears, in the render area, the aspect the subpass leaves unresolved (a
        // resolved one is written whole there).
        let ds_clear = sp.depth_resolve.and_then(|dr| {
            let ri = dr.attachment.used()?;
            if a.rp.first_use[ri] as usize != a.subpass {
                return None;
            }
            let (att, g) = (&a.rp.attachments[ri], a.rp.attachments[ri].info.gpu);
            let depth = g.has_depth() && crate::resolve::Reduce::of(dr.depth).is_none() && att.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
            let stencil = g.has_stencil() && crate::resolve::Reduce::of(dr.stencil).is_none() && att.stencil_load_op == VK_ATTACHMENT_LOAD_OP_CLEAR;
            // SAFETY: a clear value for a depth/stencil attachment holds a depth/stencil value.
            let value = unsafe { a.clears.get(ri).copied().unwrap_or_else(zero_clear).depthStencil };
            (depth || stencil).then_some((depth, stencil, value))
        });
        if jobs.is_empty() && depth_job.is_none() {
            return;
        }
        let views = self.subpass_views();
        // (Only the render area of a view is resolved; where the pass has areas for its views, each layer has its own.)
        let areas = self.rp.as_ref().map(|a| (a.area, a.view_areas.clone()));
        let area_for = |layer: u32| areas.as_ref().map(|(all, views)| views.get(layer as usize).copied().unwrap_or(*all));
        // (A float depth image that holds its depths in a range is plain from here: the resolve reduces them as depths.)
        if let Some((src, dst, _, _)) = &depth_job {
            self.set_depth_range(src.target(), None);
            self.set_depth_range(dst.target(), None);
        }
        self.stream.end_pass();
        if let Some((src, dst, depth, stencil)) = depth_job {
            let (full_w, full_h, _) = dst.image.mip_extent(dst.base_mip);
            let layers: Vec<u32> = match &views {
                Some(v) => v.iter().copied().filter(|&l| l < dst.layer_count.min(src.layer_count)).collect(),
                None => (0..dst.layer_count.min(src.layer_count)).collect(),
            };
            let format = dst.info.gpu;
            for &layer in &layers {
                let (Some((depth, stencil, value)), Some(d)) = (ds_clear, dst.attachment(layer)) else { continue };
                let (at, (w, h)) = clip_to_area(area_for(layer), full_w, full_h);
                let key = crate::clear::ClearKey { colors: Vec::new(), depth_stencil: Some((format, depth, stencil)), samples: 1 };
                let values = crate::clear::ClearValues { colors: Vec::new(), depth: value.depth, stencil: value.stencil };
                self.stream.begin_render_pass(RenderPassDesc {
                    color: Vec::new(),
                    depth_stencil: Some(DepthStencilAttachment {
                        view: d,
                        depth: format.has_depth().then_some((LoadOp::Load, true)),
                        stencil: format.has_stencil().then_some((LoadOp::Load, true)),
                        depth_read_only: false,
                        stencil_read_only: false,
                    }),
                    occlusion_query_set: None,
                });
                let rect = VkRect2D { offset: VkOffset2D { x: at.0, y: at.1 }, extent: VkExtent2D { width: w, height: h } };
                let (tw, th, _) = dst.image.mip_extent(dst.base_mip);
                crate::clear::clear_rects(self.dev, self.stream, &key, &values, &[rect], (tw, th));
                self.stream.end_pass();
            }
            for layer in layers {
                let Some(d) = dst.attachment(layer) else { continue };
                let (at, (w, h)) = clip_to_area(area_for(layer), full_w, full_h);
                // (A format that has both aspects is sampled through the view of each.)
                let read = |aspect| src.samples(layer, Some(aspect));
                let samples = src.image.samples;
                let mk = |view| crate::resolve::DepthRegion { src: view, dst: d, format, samples, src_at: at, dst_at: (at.0 as u32, at.1 as u32), size: (w, h) };
                // (A view of an aspect the format lacks is invalid: it is made only for the aspects it has.)
                if let (Some(reduce), true) = (depth, format.has_depth()) {
                    if let Some(v) = read(TextureAspect::DepthOnly) {
                        crate::resolve::draw_depth(self.dev, self.stream, &mk(v), reduce);
                    }
                }
                if let (Some(reduce), true) = (stencil, format.has_stencil()) {
                    if let Some(v) = read(TextureAspect::StencilOnly) {
                        crate::resolve::draw_stencil(self.dev, self.stream, &mk(v), reduce);
                    }
                }
            }
        }
        for (src, dst, zero, skip_transfer) in jobs {
            let (full_w, full_h, _) = dst.image.mip_extent(dst.base_mip);
            let layers: Vec<u32> = match &views {
                Some(v) => v.iter().copied().filter(|&l| l < dst.layer_count.min(src.layer_count)).collect(),
                None => (0..dst.layer_count.min(src.layer_count)).collect(),
            };
            let raw = dst.raw_format().filter(|_| skip_transfer);
            for layer in layers {
                let (at, (w, h)) = clip_to_area(area_for(layer), full_w, full_h);
                let (s, d) = match raw {
                    Some(f) => (src.samples_as(layer, f), dst.attachment_as(layer, f)),
                    None => (src.samples(layer, None), dst.attachment(layer)),
                };
                let (Some(s), Some(d)) = (s, d) else { continue };
                let region = crate::resolve::Region {
                    src: s,
                    dst: d,
                    format: raw.unwrap_or(dst.info.gpu),
                    samples: src.image.samples,
                    src_at: at,
                    dst_at: (at.0 as u32, at.1 as u32),
                    size: (w, h),
                    depth_slice: dst.depth_slice(layer),
                    zero,
                };
                crate::resolve::draw(self.dev, self.stream, &region);
            }
        }
    }

    /// The views of the active subpass (the set bits of its view mask), when it has one: a multiview draw renders each
    /// view to the layer of its number.
    fn subpass_views(&self) -> Option<Vec<u32>> {
        let a = self.rp.as_ref()?;
        let mask = a.rp.subpasses.get(a.subpass)?.view_mask;
        (mask != 0).then(|| (0..32).filter(|b| mask >> b & 1 != 0).collect())
    }

    /// The layers of the attachments the active subpass renders to: its views, or all the layers of the framebuffer.
    fn subpass_layers(&self) -> Vec<u32> {
        self.subpass_views().unwrap_or_else(|| (0..self.rp.as_ref().map_or(1, |a| a.fb.layers).max(1)).collect())
    }

    /// The groups of color targets the active subpass renders to, the lowest first (a subpass with more color attachments than
    /// a WebGPU pass has targets is drawn group by group; the groups that hold no attachment are not drawn).
    fn subpass_groups(&self) -> Vec<u32> {
        let Some(a) = self.rp.as_ref() else { return vec![0] };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return vec![0] };
        let width = crate::pipeline::target_width(self.dev);
        let mut groups: Vec<u32> = sp
            .colors
            .iter()
            .enumerate()
            .filter(|(_, r)| r.used().is_some())
            .filter_map(|(i, _)| crate::pipeline::Targets::slot_in(&a.locations, i))
            .map(|slot| (slot / width) as u32)
            .collect();
        groups.sort_unstable();
        groups.dedup();
        if groups.is_empty() {
            groups.push(0);
        }
        groups
    }

    /// The target of the pass of the current group that the color attachment at `slot` is (`None`: another group's).
    fn group_target(&self, slot: usize) -> Option<usize> {
        let a = self.rp.as_ref()?;
        let width = crate::pipeline::target_width(self.dev);
        (slot / width == a.group as usize).then_some(slot % width)
    }

    /// The samples of the attachments of the active subpass (1 when none is multisampled): each draw is made once for each,
    /// to the layer of the sample.
    fn subpass_samples(&self) -> u32 {
        let Some(a) = self.rp.as_ref() else { return 1 };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return 1 };
        sp.colors.iter().chain(sp.depth.iter()).filter_map(|r| r.used()).filter_map(|idx| a.views.get(idx)).map(|v| v.image.samples).max().unwrap_or(1)
    }

    /// Whether the active subpass is a custom resolve (`VK_EXT_custom_resolve`): its draws are made once for each pixel.
    pub(super) fn in_custom_resolve(&self) -> bool {
        self.rp.as_ref().and_then(|a| a.rp.subpasses.get(a.subpass)).is_some_and(|sp| sp.custom_resolve)
    }

    /// The samples a draw with `g` makes: those of the attachments of the active subpass, or the pipeline's when the subpass has
    /// none (it rasterizes with the samples the pipeline says, into the dummy attachment of every sample's pass).
    fn draw_samples(&self, g: &crate::pipeline::Graphics) -> u32 {
        let attachments = self.rp.as_ref().is_some_and(|a| a.rp.renders_to_attachments(a.subpass));
        if attachments {
            self.subpass_samples()
        } else {
            self.effective_samples(g).max(1)
        }
    }

    /// Begins the multisampled rendering of a subpass that renders its single-sampled attachments with several samples
    /// (`VkMultisampledRenderToSingleSampledInfoEXT`): each of them is replaced, for the subpass, by a multisampled image of
    /// the emulation's own that holds the attachment's contents in every sample when the subpass keeps them (an attachment
    /// the subpass clears is cleared there). [`Exec::finish_subpass`] resolves the images back into the attachments.
    fn enter_single(&mut self) {
        let Some(a) = self.rp.as_ref() else { return };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return };
        let samples = sp.single_samples;
        if samples <= 1 {
            return;
        }
        let rendered: Vec<usize> = sp.colors.iter().chain(sp.depth.iter()).filter_map(AttRef::used).collect();
        let mut used: Vec<usize> = rendered.iter().copied().chain(sp.inputs.iter().filter_map(AttRef::used)).collect();
        used.sort_unstable();
        used.dedup();
        // The attachments to replace, and whether the replacement starts with the attachment's contents.
        let mut wanted: Vec<(usize, Arc<ImageView>, bool)> = Vec::new();
        for idx in used {
            let Some(view) = a.views.get(idx).filter(|v| v.image.samples == 1) else { continue };
            let att = &a.rp.attachments[idx];
            let first = a.rp.first_use[idx] as usize == a.subpass;
            let defined = att.initial_layout != VK_IMAGE_LAYOUT_UNDEFINED;
            let keeps = |op| matches!(load_op(op, (), first, defined), LoadOp::Load);
            let g = att.info.gpu;
            let fill = !rendered.contains(&idx) || (g.has_depth() || !g.has_stencil()) && keeps(att.load_op) || g.has_stencil() && keeps(att.stencil_load_op);
            wanted.push((idx, view.clone(), fill));
        }
        let mut single = Vec::new();
        for (idx, orig, fill) in wanted {
            let Some(ms) = self.single_view(&orig, samples) else {
                diag("a multisampled-render-to-single-sampled attachment has no multisampled image");
                continue;
            };
            if fill {
                self.unresolve(&orig, &ms);
            }
            single.push(Single { idx, orig, ms });
        }
        if let Some(a) = self.rp.as_mut() {
            for s in &single {
                a.views[s.idx] = s.ms.clone();
            }
            a.single = single;
        }
    }

    /// A multisampled image of the emulation's own with the layers of `orig` (one layer, one level of it), and a view of it.
    fn single_view(&self, orig: &Arc<ImageView>, samples: u32) -> Option<Arc<ImageView>> {
        let img = &orig.image;
        if img.image_type != VK_IMAGE_TYPE_2D {
            return None;
        }
        let (width, height, _) = img.mip_extent(orig.base_mip);
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = orig.info.vk;
        ci.extent = VkExtent3D { width, height, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = orig.layer_count;
        ci.samples = samples as _;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        let kept = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        ci.usage = img.usage & kept | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        let image = Image::new_transient(self.dev, &ci).inspect_err(|e| diag(&format!("the multisampled stand-in of an attachment cannot be made ({e})"))).ok()?;
        // SAFETY: plain data; the fields that matter are set below (the identity mapping is all zeros).
        let mut vi: VkImageViewCreateInfo = unsafe { std::mem::zeroed() };
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vi.format = orig.info.vk;
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: orig.aspect_mask, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: orig.layer_count };
        ImageView::new(&image, &vi).ok()
    }

    /// Copies the layers of `orig` into every sample of the layers of `ms` (the open pass ends: the subpass begins after).
    fn unresolve(&mut self, orig: &ImageView, ms: &ImageView) {
        let (Some(from), Some(to)) = (orig.target().tex(), ms.image.tex()) else { return };
        let (width, height, _) = orig.image.mip_extent(orig.base_mip);
        self.stream.end_pass();
        for layer in 0..orig.layer_count {
            for sample in 0..ms.image.samples {
                self.stream.command(Command::CopyTextureToTexture {
                    src: TextureCopy { texture: from, mip_level: orig.base_mip, origin: Origin3d { x: 0, y: 0, z: orig.base_layer + layer }, aspect: TextureAspect::All },
                    dst: TextureCopy { texture: to, mip_level: 0, origin: Origin3d { x: 0, y: 0, z: ms.image.sample_layer(layer, sample) }, aspect: TextureAspect::All },
                    size: Extent3d { width, height, depth_or_array_layers: 1 },
                });
            }
        }
    }

    /// The stand-in of `view`, while the active subpass renders its single-sampled image with several samples (a multisampled
    /// one), or renders to attachments of several sizes (one of the smallest size).
    fn single_of(&self, view: &Arc<ImageView>) -> Option<Arc<ImageView>> {
        let a = self.rp.as_ref()?;
        a.single.iter().find(|s| s.orig.image.id == view.image.id).map(|s| s.ms.clone()).or_else(|| a.fits.iter().find(|f| f.orig.image.id == view.image.id).map(|f| f.fit.clone()))
    }

    /// Brings the attachments the active subpass renders to to one size: a framebuffer's attachments may be larger than the
    /// framebuffer, and than each other, where a WebGPU pass needs the same size of all of them. Each one that is larger than the
    /// smallest is replaced, for the subpass, by an image of the emulation's own of that size, which starts with the attachment's
    /// texels; [`Exec::finish_subpass`] copies them back.
    fn enter_fit(&mut self) {
        let Some(a) = self.rp.as_ref() else { return };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return };
        let mut rendered: Vec<usize> = sp.colors.iter().chain(sp.depth.iter()).filter_map(AttRef::used).filter(|&i| a.views.get(i).is_some_and(|v| v.image.image_type != VK_IMAGE_TYPE_3D)).collect();
        rendered.sort_unstable();
        rendered.dedup();
        let size = |idx: usize| {
            let v = &a.views[idx];
            let (w, h, _) = v.image.mip_extent(v.base_mip);
            (w, h)
        };
        let smallest = rendered.iter().fold((u32::MAX, u32::MAX), |m, &i| (m.0.min(size(i).0), m.1.min(size(i).1)));
        let wanted: Vec<(usize, Arc<ImageView>)> = rendered.into_iter().filter(|&i| size(i) != smallest).map(|i| (i, a.views[i].clone())).collect();
        let mut fits = Vec::new();
        for (idx, orig) in wanted {
            let Some(fit) = self.fit_view(&orig, smallest) else {
                diag("an attachment larger than the others has no stand-in of their size");
                continue;
            };
            self.stream.end_pass();
            self.copy_fit(&orig, &fit);
            fits.push(Fit { idx, orig, fit });
        }
        if let Some(a) = self.rp.as_mut() {
            for f in &fits {
                a.views[f.idx] = f.fit.clone();
            }
            a.fits = fits;
        }
    }

    /// Ends the subpass's stand-ins of the attachments larger than the others: their texels go back into the attachments.
    fn leave_fit(&mut self) {
        let Some(fits) = self.rp.as_mut().map(|a| std::mem::take(&mut a.fits)).filter(|f| !f.is_empty()) else { return };
        self.stream.end_pass();
        for f in fits {
            if let Some(a) = self.rp.as_mut() {
                a.views[f.idx] = f.orig.clone();
            }
            self.copy_fit(&f.fit, &f.orig);
            // (The copies that named the stand-in are not submitted yet.)
            f.fit.image.release_with(self.stream);
        }
    }

    /// An image of the emulation's own of `size` with the layers of `orig` (one level of it), and a view of it.
    fn fit_view(&self, orig: &Arc<ImageView>, (width, height): (u32, u32)) -> Option<Arc<ImageView>> {
        let img = &orig.image;
        // SAFETY: plain data; the fields that matter are set below.
        let mut ci: VkImageCreateInfo = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = img.image_type;
        ci.format = orig.info.vk;
        ci.extent = VkExtent3D { width, height, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = orig.layer_count;
        ci.samples = img.samples as _;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        let kept = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        ci.usage = img.usage & kept | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        let image = Image::new_transient(self.dev, &ci).inspect_err(|e| diag(&format!("the stand-in of an attachment larger than the others cannot be made ({e})"))).ok()?;
        // SAFETY: plain data; the fields that matter are set below (the identity mapping is all zeros).
        let mut vi: VkImageViewCreateInfo = unsafe { std::mem::zeroed() };
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.viewType = if img.image_type == VK_IMAGE_TYPE_1D { VK_IMAGE_VIEW_TYPE_1D_ARRAY } else { VK_IMAGE_VIEW_TYPE_2D_ARRAY };
        vi.format = orig.info.vk;
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: orig.aspect_mask, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: orig.layer_count };
        ImageView::new(&image, &vi).ok()
    }

    /// Copies the layers of the view `from` that the smaller of the two covers into the view `to` (the open pass ends: the
    /// subpass begins after, or ended before).
    fn copy_fit(&mut self, from: &ImageView, to: &ImageView) {
        let (fw, fh, _) = from.image.mip_extent(from.base_mip);
        let (tw, th, _) = to.image.mip_extent(to.base_mip);
        let extent = VkExtent3D { width: fw.min(tw), height: fh.min(th), depth: 1 };
        for layer in 0..from.layer_count.min(to.layer_count) {
            let layers = |v: &ImageView| VkImageSubresourceLayers { aspectMask: v.aspect_mask, mipLevel: v.base_mip, baseArrayLayer: v.base_layer + layer, layerCount: 1 };
            let copy = VkImageCopy { srcSubresource: layers(from), srcOffset: VkOffset3D { x: 0, y: 0, z: 0 }, dstSubresource: layers(to), dstOffset: VkOffset3D { x: 0, y: 0, z: 0 }, extent };
            self.copy_image(&from.image, &to.image, &copy);
        }
    }

    fn begin_subpass(&mut self, rest: &[Cmd]) {
        // (The epilogue is the open pass's: a pass the subpass continues keeps the resolves of the queries that ended in it.)
        // The offsets of the density map come with the end of the subpass.
        // (Only a pass with a density map has them: the others' commands are not looked through.)
        let has_density = self.rp.as_ref().is_some_and(|a| a.rp.density.is_some());
        let offsets = rest.iter().filter(|_| has_density).take_while(|c| !matches!(c, Cmd::NextSubpass | Cmd::EndRenderPass)).find_map(|c| match c {
            Cmd::FragmentDensityOffsets(o) => Some(o.clone()),
            _ => None,
        });
        if let Some(a) = self.rp.as_mut() {
            a.density_offsets = offsets.unwrap_or_default();
        }
        // A subpass drawn into the natively multisampled stand-ins of its attachments, or one drawn sample by sample, which reads and
        // writes the sample layers (see `crate::native_ms`).
        let native = self.native_plan(rest);
        if native.is_none() {
            self.layers_for_subpass();
        }
        self.enter_single();
        self.enter_fit();
        if let Some(used) = native {
            self.enter_native(used);
        }
        let first_layer = self.subpass_views().map_or(0, |v| v[0]);
        let first_group = self.subpass_groups()[0];
        if let Some(a) = self.rp.as_mut() {
            a.layer = first_layer;
            a.sample = 0;
            a.group = first_group;
        }
        let Some(mut desc) = self.subpass_desc(rest) else {
            diag("render pass attachments are not bound to images");
            return;
        };
        self.clear_other_layers(&desc);
        self.pass_query_set = desc.occlusion_query_set;
        self.add_count_attachment(&mut desc);
        let area_clears = self.area_clears(&mut desc);
        self.clear_stencil_by_copy(&mut desc);
        let start = self.stream.begin_render_pass(desc);
        if !area_clears.is_empty() {
            let rect = VkClearRect { rect: self.rp.as_ref().map_or(VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 0, height: 0 } }, |a| a.area_of(a.layer)), baseArrayLayer: 0, layerCount: 1 };
            self.clear_attachment_rects(&area_clears, &[rect]);
        }
        if let Some(a) = self.rp.as_mut() {
            a.started = true;
        }
        // A query that began before the pass (an occlusion query, or a statistics query counting its fragments) counts in it.
        if start == PassStart::Started {
            self.epilogue.clear();
            self.restart_span();
        }
        self.applied = Applied::default();
    }

    /// The attachments a pass clears when it begins, when the render area leaves out part of them: WebGPU's clear load ops
    /// clear them whole, so those become loads (in `desc`) and the clears of the area are returned, for draws to do once
    /// the pass has begun.
    fn area_clears(&self, desc: &mut RenderPassDesc) -> Vec<VkClearAttachment> {
        let Some(a) = self.rp.as_ref().filter(|a| a.area_is_partial(a.layer, a.fb.width, a.fb.height)) else { return Vec::new() };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return Vec::new() };
        let mut out = Vec::new();
        for (i, r) in sp.colors.iter().enumerate() {
            let (Some(idx), Some(slot)) = (r.used(), crate::pipeline::Targets::slot_in(&a.locations, i)) else { continue };
            let Some(slot) = self.group_target(slot) else { continue };
            if let Some(Some(c)) = desc.color.get_mut(slot) {
                if matches!(c.load, LoadOp::Clear(_)) {
                    c.load = LoadOp::Load;
                    out.push(VkClearAttachment { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, colorAttachment: i as u32, clearValue: a.clears.get(idx).copied().unwrap_or_else(zero_clear) });
                }
            }
        }
        if let (Some(ds), Some(idx)) = (desc.depth_stencil.as_mut(), sp.depth.and_then(|r| r.used())) {
            let mut aspects = 0;
            if let Some((l, st)) = ds.depth.filter(|(l, _)| matches!(l, LoadOp::Clear(_))) {
                let _ = l;
                ds.depth = Some((LoadOp::Load, st));
                aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
            }
            if let Some((l, st)) = ds.stencil.filter(|(l, _)| matches!(l, LoadOp::Clear(_))) {
                let _ = l;
                ds.stencil = Some((LoadOp::Load, st));
                aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
            }
            if aspects != 0 {
                out.push(VkClearAttachment { aspectMask: aspects, colorAttachment: 0, clearValue: a.clears.get(idx).copied().unwrap_or_else(zero_clear) });
            }
        }
        out
    }

    /// Resolves the slot of an occlusion query pool right after the open render pass ends.
    fn resolve_slot(&mut self, pool: &Arc<QueryPool>, slot: u32) {
        let (Some(set), Some(dst)) = (pool.set, pool.resolve) else { return };
        self.epilogue.push(Command::ResolveQuerySet { set, first: slot, count: 1, dst, dst_offset: slot as u64 * RESOLVE_STRIDE });
        self.stream.set_pass_epilogue(self.epilogue.clone());
    }

    /// The layers after the first of a layered framebuffer (and the samples of each layer, of multisampled attachments), and the
    /// groups of color targets after the first, whose attachments the subpass clears: passes of their own do that, as the pass
    /// that follows begins at the first layer of the first group. With several views, an attachment's clear covers the
    /// views of every subpass that uses it (the views of this one are not the only layers it clears).
    fn clear_other_layers(&mut self, first: &RenderPassDesc) {
        let has_clear = |d: &RenderPassDesc| {
            d.color.iter().flatten().any(|c| matches!(c.load, LoadOp::Clear(_)))
                || d.depth_stencil.as_ref().is_some_and(|d| matches!(d.depth, Some((LoadOp::Clear(_), _))) || matches!(d.stencil, Some((LoadOp::Clear(_), _))))
        };
        let groups = self.subpass_groups();
        // (The pass of the first group clears the depth and the stencil in every layer: the other groups' passes only load them.)
        if !has_clear(first) && groups.len() == 1 {
            return;
        }
        let layers = self.subpass_layers();
        let samples = self.subpass_samples();
        // The views each attachment is used with, when the render pass has views.
        let union: Vec<u32> = match self.rp.as_ref() {
            Some(a) if self.subpass_views().is_some() => {
                let mut u = vec![0u32; a.rp.attachments.len()];
                for sp in &a.rp.subpasses {
                    for idx in sp.colors.iter().chain(sp.resolves.iter()).chain(sp.inputs.iter()).chain(sp.depth.iter()).filter_map(|r| r.used()) {
                        u[idx] |= sp.view_mask;
                    }
                }
                u
            }
            _ => Vec::new(),
        };
        let mut todo: Vec<(u32, u32, u32)> = Vec::new();
        for &group in &groups {
            let mut here: Vec<(u32, u32)> = layers.iter().flat_map(|&l| (0..samples).map(move |s| (l, s))).collect();
            if group == groups[0] {
                here.remove(0);
            }
            for l in 0..32u32 {
                if !layers.contains(&l) && union.iter().any(|m| m >> l & 1 != 0) {
                    here.extend((0..samples).map(|s| (l, s)));
                }
            }
            todo.extend(here.into_iter().map(|(l, s)| (l, s, group)));
        }
        for &(layer, sample, group) in &todo {
            if let Some(a) = self.rp.as_mut() {
                a.layer = layer;
                a.sample = sample;
                a.group = group;
            }
            if let Some(mut desc) = self.subpass_desc(&[]) {
                if !union.is_empty() {
                    self.keep_unused_layer(&mut desc, layer, &union);
                }
                if group != groups[0] {
                    if let Some(d) = desc.depth_stencil.as_mut() {
                        d.depth = d.depth.map(|(_, s)| (LoadOp::Load, s));
                        d.stencil = d.stencil.map(|(_, s)| (LoadOp::Load, s));
                    }
                }
                if !has_clear(&desc) {
                    continue;
                }
                // (A render area that leaves out part of the attachments is cleared by draws, in the pass.)
                let area_clears = self.area_clears(&mut desc);
                self.clear_stencil_by_copy(&mut desc);
                self.stream.begin_render_pass(desc);
                if !area_clears.is_empty() {
                    let area = self.rp.as_ref().map(|a| a.area_of(a.layer));
                    let rect = VkClearRect { rect: area.unwrap_or(VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 0, height: 0 } }), baseArrayLayer: 0, layerCount: 1 };
                    self.clear_attachment_rects(&area_clears, &[rect]);
                }
                self.stream.end_pass();
            }
        }
        if let Some(a) = self.rp.as_mut() {
            a.layer = layers[0];
            a.sample = 0;
            a.group = groups[0];
        }
    }

    /// `desc` (of layer `layer`) loads the attachments that are not used with that view, whose clears leave it alone.
    fn keep_unused_layer(&self, desc: &mut RenderPassDesc, layer: u32, union: &[u32]) {
        let Some(a) = self.rp.as_ref() else { return };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return };
        let uses = |idx: usize| union.get(idx).is_some_and(|m| m >> layer & 1 != 0);
        for (i, r) in sp.colors.iter().enumerate() {
            let (Some(idx), Some(slot)) = (r.used(), crate::pipeline::Targets::slot_in(&a.locations, i)) else { continue };
            let Some(slot) = self.group_target(slot) else { continue };
            if let Some(Some(c)) = desc.color.get_mut(slot) {
                if !uses(idx) {
                    c.load = LoadOp::Load;
                }
            }
        }
        if let (Some(ds), Some(idx)) = (desc.depth_stencil.as_mut(), sp.depth.and_then(|r| r.used())) {
            if !uses(idx) {
                ds.depth = ds.depth.map(|(_, s)| (LoadOp::Load, s));
                ds.stencil = ds.stencil.map(|(_, s)| (LoadOp::Load, s));
            }
        }
    }

    /// Begins a pass again that something ended (never inside a render pass in valid Vulkan): the attachments keep
    /// their contents.
    fn resume_pass(&mut self) -> bool {
        // (The pass of a target is the same until a command changes the state: the multisampled subpass a draw is made in sample by
        // sample comes back to the passes of its samples for every draw.)
        let at = self.rp.as_ref().map(|a| (a.layer, a.sample, a.group));
        let serial = self.templates.serial();
        let cached = self.resume_descs.iter().find(|(s, t, _)| *s == serial && Some(*t) == at).map(|(_, _, d)| d.clone());
        let desc = match cached {
            Some(d) => d,
            None => {
                let Some(mut desc) = self.subpass_desc(&[]) else { return false };
                for c in desc.color.iter_mut().flatten() {
                    c.load = LoadOp::Load;
                }
                if let Some(d) = desc.depth_stencil.as_mut() {
                    d.depth = d.depth.map(|(_, s)| (LoadOp::Load, s));
                    d.stencil = d.stencil.map(|(_, s)| (LoadOp::Load, s));
                }
                // (Only the pass of the first group counts the queries: the others make the same draws again.)
                let counts = self.rp.as_ref().is_some_and(|a| a.group == self.subpass_groups()[0]);
                desc.occlusion_query_set = self.pass_query_set.filter(|_| counts);
                if let Some(t) = at {
                    self.resume_descs.retain(|(s, _, _)| *s == serial);
                    if self.resume_descs.len() < 64 {
                        self.resume_descs.push((serial, t, desc.clone()));
                    }
                }
                desc
            }
        };
        let mut desc = desc;
        self.add_count_attachment(&mut desc);
        let start = self.stream.begin_render_pass(desc);
        if start == PassStart::Started {
            self.epilogue.clear();
            self.restart_span();
        }
        self.resumed = Some(start);
        self.applied = Applied::default();
        true
    }

    /// Starts the count of the queries active now in the open pass, ending the count that ran: the occlusion query and the
    /// statistics query that counts fragment shader invocations. One slot of the pass's query set serves them all (the
    /// pool whose set it is counts in it, the others resolve a copy of it), so the count starts again whenever one of
    /// them begins or ends, and when a pass begins that something else ended.
    pub(super) fn restart_span(&mut self) {
        if self.stream.occlusion_open() {
            self.stream.pass_command(Command::EndOcclusionQuery);
        }
        let Some(set) = self.stream.render_pass().and_then(|d| d.occlusion_query_set) else { return };
        let active: Vec<(Arc<QueryPool>, u32)> = [self.stats_fragments.clone(), self.open_query.clone()].into_iter().flatten().filter(|(p, _)| p.set.is_some()).collect();
        let Some(primary) = active.iter().position(|(p, _)| p.set == Some(set)) else { return };
        let Some(slot) = active[primary].0.claim_slot(active[primary].1) else { return };
        self.stream.pass_command(Command::BeginOcclusionQuery(slot));
        self.resolve_slot(&active[primary].0, slot);
        for (i, (rider, query)) in active.iter().enumerate().filter(|(i, _)| *i != primary) {
            let _ = i;
            let (Some(dst), Some(own)) = (rider.resolve, rider.claim_slot(*query)) else { continue };
            self.epilogue.push(Command::ResolveQuerySet { set, first: slot, count: 1, dst, dst_offset: own as u64 * RESOLVE_STRIDE });
        }
        self.stream.set_pass_epilogue(self.epilogue.clone());
    }

    /// Continues the subpass in the pass that renders to `layer` of the attachments, to the layer of `sample` of a
    /// multisampled one, the color attachments of the group `group`.
    fn set_target(&mut self, layer: u32, sample: u32, group: u32) {
        let from = match self.rp.as_mut() {
            Some(a) if a.layer != layer || a.sample != sample || a.group != group => {
                let from = (a.layer, a.sample, a.group);
                a.layer = layer;
                a.sample = sample;
                a.group = group;
                Some(from)
            }
            Some(_) if !self.stream.render_pass_open() => None,
            _ => return,
        };
        // (A draw that lets the passes of its targets be set aside, rather than ended, comes back to them for its next target.)
        let lanes = self.stream.lanes();
        if !lanes {
            self.stream.end_pass();
            self.lane_applied.clear();
        }
        // A pass set aside keeps what was bound in it: what the pass that goes aside has bound is kept, and taken again when the
        // stream goes on with the pass of the target (which is the one set aside when the target was left last: passes are only
        // set aside here, and one that ended is begun anew).
        // (`VK_TWILIGHT_LANE_STATE=0`: every pass taken again binds everything anew.)
        static KEEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let keep = *KEEP.get_or_init(|| std::env::var_os("VK_TWILIGHT_LANE_STATE").is_none_or(|v| v != "0"));
        if let (true, Some(from)) = (keep && lanes && self.stream.render_pass_open(), from) {
            // (Moved: `resume_pass` starts the pass it goes to with nothing known bound.)
            let kept = std::mem::take(&mut self.applied);
            match self.lane_applied.iter_mut().find(|(t, _)| *t == from) {
                Some(slot) => slot.1 = kept,
                None => self.lane_applied.push((from, kept)),
            }
        }
        let serial = self.stream.pass_serial();
        self.resumed = None;
        self.resume_pass();
        let to = (layer, sample, group);
        let at = self.lane_applied.iter().position(|(t, _)| *t == to);
        if let Some(i) = at {
            let (_, kept) = self.lane_applied.swap_remove(i);
            if lanes && self.resumed == Some(PassStart::Continued) && self.stream.pass_serial() != serial && self.stream.lanes() {
                self.applied = kept;
            }
        }
    }

    /// Whether the draws of a multisampled subpass to the targets of its samples may be made pass by pass (see [`CommandStream::set_lanes`]):
    /// `pipe` draws with nothing but the attachments of the subpass to write, so that what is drawn to one sample does not depend on
    /// the draws to the others (they are in passes of their own, which end in the order they began, not the order of the draws).
    fn draw_in_lanes(&self, pipe: &Pipeline, g: &crate::pipeline::Graphics, samples: u32) -> bool {
        use crate::descriptor::EntryKind::*;
        let reads_only = pipe.groups.iter().all(|gs| {
            !gs.arena_writable
                && gs.entries.iter().all(|e| match e.kind {
                    UniformBuffer | SampledImage | CombinedImageSampler | Sampler | UniformTexelBuffer => true,
                    StorageBuffer => !e.writable,
                    _ => false,
                })
        });
        // (Every attachment has a layer for each sample: with one that is shared, the samples' draws to it would not be in order.)
        let attachments = self.rp.as_ref().is_some_and(|a| {
            let Some(sp) = a.rp.subpasses.get(a.subpass) else { return false };
            a.rp.renders_to_attachments(a.subpass)
                && sp.colors.iter().chain(sp.depth.iter()).filter_map(|r| r.used()).all(|idx| a.views.get(idx).is_some_and(|v| v.image.samples == samples))
        });
        samples > 1
            && reads_only
            && attachments
            && !pipe.arena_buffers
            && !g.serial_prims
            && !g.ms_once
            && g.geom.is_none()
            && g.tess.is_none()
            && g.mesh.is_none()
            && !g.vs_capture
            && g.xfb.is_none()
            && !self.xfb_counting()
            && !self.in_custom_resolve()
            && self.pass_query_set.is_none()
            && !self.stream.occlusion_open()
            && self.exact_occ.is_none()
            && self.restart_list.is_none()
    }

    /// Size of the attachments of the active render pass.
    fn target_size(&self) -> (u32, u32) {
        match &self.rp {
            Some(a) => (a.fb.width, a.fb.height),
            None => (1, 1),
        }
    }

    // -----------------------------------------------------------------------------------------------------------
    // Draws and dispatches
    // -----------------------------------------------------------------------------------------------------------

    /// The view and sampler (the layout's immutable one when the descriptor has none) of the descriptor
    /// `(set, binding, element)` bound for `bp`.
    fn bound_image(&self, bp: usize, set: u32, binding: u32, element: u32) -> Option<(Option<Arc<ImageView>>, Option<Arc<Sampler>>)> {
        let bound = self.sets[bp].get(set as usize).and_then(|b| b.as_ref())?;
        let (bi, lb) = bound.set.layout.find(binding)?;
        let data = lock(&bound.set.data);
        match data.slots.get(bi).and_then(|s| s.get(element as usize))? {
            crate::descriptor::Descriptor::Image { view, sampler } => {
                Some((view.clone(), sampler.clone().or_else(|| lb.immutable_samplers.get(element as usize).cloned())))
            }
            _ => None,
        }
    }

    /// The tensor view of the tensor descriptor `(set, binding, element)` bound for `bp`.
    fn bound_tensor(&self, bp: usize, set: u32, binding: u32, element: u32) -> Option<Arc<crate::tensor::TensorView>> {
        let bound = self.sets[bp].get(set as usize).and_then(|b| b.as_ref())?;
        let (bi, _) = bound.set.layout.find(binding)?;
        let data = lock(&bound.set.data);
        match data.slots.get(bi).and_then(|s| s.get(element as usize))? {
            crate::descriptor::Descriptor::Tensor(v) => Some(v.clone()),
            _ => None,
        }
    }

    /// The buffer view of the texel buffer descriptor `(set, binding, element)` bound for `bp`.
    fn bound_texel(&self, bp: usize, set: u32, binding: u32, element: u32) -> Option<Arc<crate::bufview::BufferView>> {
        let bound = self.sets[bp].get(set as usize).and_then(|b| b.as_ref())?;
        let (bi, _) = bound.set.layout.find(binding)?;
        let data = lock(&bound.set.data);
        match data.slots.get(bi).and_then(|s| s.get(element as usize))? {
            crate::descriptor::Descriptor::TexelBuffer(v) => Some(v.clone()),
            _ => None,
        }
    }

    /// Reads the sets bound with offsets into descriptor buffers (`VK_EXT_descriptor_buffer`) as they are now and binds what they hold, ahead
    /// of a draw or a dispatch (the descriptor buffer may have been written by the commands before: a pass is ended when it must be read
    /// from the GPU, and the caller resumes it).
    fn resolve_descriptor_buffers(&mut self, bp: usize) {
        for idx in 0..self.desc_sets[bp].len() {
            let Some(r) = self.desc_sets[bp][idx].clone() else { continue };
            let lay = crate::descbuf::buffer_layout(&r.layout);
            let set = match self.desc_buffers.get(r.index as usize).cloned().flatten() {
                Some((buffer, base)) => {
                    let at = base + r.offset;
                    let bytes = self.buffer_contents(&buffer, at, lay.size);
                    Some(crate::descbuf::decode(self.dev, &mut self.desc_cache, (r.layout.id, buffer.id, at), &r.layout, &lay, &bytes))
                }
                None => {
                    diag(&format!("set {idx} reads descriptor buffer {}, which is not bound", r.index));
                    None
                }
            };
            if self.sets[bp].len() <= idx {
                self.sets[bp].resize_with(idx + 1, || None);
            }
            self.sets[bp][idx] = set.map(|set| BoundSet { set, dynamic: Vec::new() });
        }
    }

    /// Brings the mirrors of the texel buffers `pipe` reads up to date (outside a pass: an open pass is ended and the
    /// caller resumes it) and remembers the ones its shaders write.
    fn sync_texel_buffers(&mut self, pipe: &Pipeline, bp: usize) {
        let mut views: Vec<(Arc<crate::bufview::BufferView>, bool)> = Vec::new();
        for g in &pipe.groups {
            for e in g.entries.iter().filter(|e| matches!(e.kind, EntryKind::UniformTexelBuffer | EntryKind::StorageTexelBuffer)) {
                if let Some(v) = self.bound_texel(bp, e.set, e.binding, e.element) {
                    views.push((v, e.kind == EntryKind::StorageTexelBuffer && e.writable));
                }
            }
        }
        if views.iter().any(|(v, _)| v.stale()) {
            self.stream.end_pass();
            for (v, _) in views.iter().filter(|(v, _)| v.stale()) {
                v.refresh(self.stream);
            }
        }
        for (v, writes) in views {
            if writes && !self.texel_pending.iter().any(|p| Arc::ptr_eq(p, &v)) {
                self.texel_pending.push(v);
            }
        }
    }

    /// WebGPU rejects a pass that uses a buffer as writable storage and in any other way (uniform, read-only storage)
    /// within one usage scope: a dispatch, or a whole render pass. Vulkan allows it for ranges that do not overlap, and
    /// applications do suballocate that way. This finds such uses for `pipe`'s bindings: the read-only ones of a buffer
    /// that the same draw or dispatch also writes are served from copies of their ranges (`snapshots`), and a draw
    /// whose uses conflict with earlier draws of the pass starts a new pass. Ends the open pass when it must copy or
    /// restart; the caller (re)opens it. `self.pending_scope` holds the draw's uses for [`Exec::commit_scope`].
    fn plan_buffer_scope(&mut self, pipe: &Pipeline, bp: usize) {
        self.snapshots.clear();
        self.writebacks.clear();
        self.pending_scope.clear();
        struct Use {
            set: u32,
            binding: u32,
            element: u32,
            buffer: Arc<Buffer>,
            start: u64,
            size: u64,
            /// A read-only binding smaller than the shader's block type: bound as a larger copy.
            padded: u64,
            kind: u8,
        }
        let mut uses: Vec<Use> = Vec::new();
        for g in &pipe.groups {
            for e in &g.entries {
                let Some(bound) = self.sets[bp].get(e.set as usize).and_then(|b| b.as_ref()) else { continue };
                let data = lock(&bound.set.data);
                let dyn_offset = bound.dynamic_offset(e.binding, e.element);
                if !matches!(e.kind, EntryKind::UniformBuffer | EntryKind::StorageBuffer) {
                    continue;
                }
                let Some((bi, _)) = bound.set.layout.find(e.binding) else { continue };
                let Some(crate::descriptor::Descriptor::Buffer { buffer, offset, range }) = data.slots.get(bi).and_then(|s| s.get(e.element as usize)) else {
                    continue;
                };
                let start = offset + dyn_offset;
                let uniform = e.kind == EntryKind::UniformBuffer;
                let size = crate::descriptor::bound_size(self.dev, buffer, start, *range, uniform, e.min_size);
                let kind = match (uniform, e.writable) {
                    (true, _) => USE_UNIFORM,
                    (false, true) => USE_STORAGE_WRITE,
                    (false, false) => USE_STORAGE_READ,
                };
                // (A written storage buffer is bound as it is, its stores must reach the buffer: unless the draw or dispatch has
                // the range copied back, for a buffer too small for the block type.)
                let padded = if size < e.min_size { e.min_size } else { 0 };
                uses.push(Use { set: e.set, binding: e.binding, element: e.element, buffer: buffer.clone(), start, size, padded, kind });
            }
        }
        let written: Vec<u64> = uses.iter().filter(|u| u.kind == USE_STORAGE_WRITE).map(|u| u.buffer.id).collect();
        let (copies, kept): (Vec<&Use>, Vec<&Use>) = uses.iter().partition(|u| u.padded != 0 || (u.kind != USE_STORAGE_WRITE && written.contains(&u.buffer.id)));
        for u in &kept {
            match self.pending_scope.iter_mut().find(|(id, _)| *id == u.buffer.id) {
                Some((_, f)) => *f |= u.kind,
                None => self.pending_scope.push((u.buffer.id, u.kind)),
            }
        }
        let render = bp == 0;
        if render {
            let current = self.stream.render_pass_open() && self.stream.pass_serial() == self.scope_serial;
            let conflict = current
                && self.pending_scope.iter().any(|(id, f)| {
                    let all = f | self.scope.get(id).copied().unwrap_or(0);
                    all & USE_STORAGE_WRITE != 0 && all & (USE_UNIFORM | USE_STORAGE_READ) != 0
                });
            if conflict {
                self.stream.end_pass();
            }
        }
        if copies.is_empty() {
            return;
        }
        self.stream.end_pass();
        for u in copies {
            let Some(src) = u.buffer.gpu() else { continue };
            let total = u.size.max(u.padded).next_multiple_of(4);
            let copy = self.stream.scratch_buffer("vk snapshot", total, gpu::buffer_usage::UNIFORM | gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_DST | gpu::buffer_usage::COPY_SRC);
            self.stream.command(Command::CopyBufferToBuffer { src, src_offset: u.start, dst: copy, dst_offset: 0, size: u.size });
            if total > u.size {
                // (Scratch space is not zeroed: what a block type reaches past the range reads zero.)
                self.stream.command(Command::ClearBuffer { buffer: copy, offset: u.size, size: Some(total - u.size) });
            }
            self.snapshots.insert((u.set, u.binding, u.element), (copy, total));
            if u.kind == USE_STORAGE_WRITE {
                self.writebacks.push((copy, 0, u.buffer.clone(), u.start, u.size));
            }
        }
    }

    /// Brings back the range of each written binding that the draw or dispatch had a larger copy of (stores past the range are
    /// dropped).
    fn flush_writebacks(&mut self) {
        self.flush_segment_ranges();
        self.flush_part_views();
        if self.writebacks.is_empty() {
            return;
        }
        self.stream.end_pass();
        // (What the arena holds of these buffers goes back first: the parts of them that come back here are newer.)
        let buffers: Vec<Arc<Buffer>> = self.writebacks.iter().map(|w| w.2.clone()).collect();
        self.settle_arena(&buffers);
        for (copy, copy_offset, buffer, start, size) in std::mem::take(&mut self.writebacks) {
            let Some(dst) = buffer.gpu() else { continue };
            self.stream.command(Command::CopyBufferToBuffer { src: copy, src_offset: copy_offset, dst, dst_offset: start, size });
            buffer.mark_range_written(start, size);
        }
    }

    /// WebGPU rejects a texture that one pass renders to and samples; Vulkan allows it for an input attachment (read at
    /// the pixel the fragment writes) and for feedback loops. A draw that samples an image the subpass also renders to
    /// reads a copy of it instead, taken before the draw (the open pass is ended and resumed with `Load`).
    fn plan_image_feedback(&mut self, pipe: &Pipeline, bp: usize) {
        self.view_snapshots.clear();
        self.ms_inputs.clear();
        self.ms_snapped = None;
        self.ms_snapped_all = None;
        self.fed_back.clear();
        if bp != 0 {
            return;
        }
        // (A pipeline that samples no image has nothing to copy: most draws.)
        let samples_images = |e: &&GroupEntry| !e.pooled && matches!(e.kind, EntryKind::InputAttachment | EntryKind::SampledImage | EntryKind::CombinedImageSampler);
        if !pipe.groups.iter().any(|g| g.entries.iter().any(|e| samples_images(&e))) {
            return;
        }
        let Some(a) = self.rp.as_ref() else { return };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return };
        let located = sp.colors.iter().enumerate().filter(|(i, _)| crate::pipeline::Targets::slot_in(&a.locations, *i).is_some()).map(|(_, r)| r);
        let written: Vec<u64> = located
            .chain(sp.depth.iter())
            .chain(sp.resolves.iter())
            .filter_map(|r| r.used())
            .filter_map(|idx| a.views.get(idx))
            .map(|v| v.image.id)
            .collect();
        if written.is_empty() {
            return;
        }
        let layer = a.layer;
        let mut copies: Vec<((u32, u32, u32), Arc<ImageView>, Option<u32>)> = Vec::new();
        for g in &pipe.groups {
            for e in g.entries.iter().filter(samples_images) {
                if let Some((Some(view), _)) = self.bound_image(bp, e.set, e.binding, e.element) {
                    // (A single-sampled attachment rendered with several samples is read through its multisampled stand-in.)
                    let view = if e.kind == EntryKind::InputAttachment { self.single_of(&view).unwrap_or(view) } else { view };
                    if written.contains(&view.image.id) {
                        // A multisampled one is copied for each sample the draw is made for (see `Exec::snapshot_ms_inputs`).
                        if view.image.samples > 1 && e.kind == EntryKind::InputAttachment {
                            self.ms_inputs.push(((e.set, e.binding, e.element), view, e.sample_array));
                            continue;
                        }
                        // An input attachment is read as one 2D layer: the one being rendered.
                        copies.push(((e.set, e.binding, e.element), view, (e.kind == EntryKind::InputAttachment).then_some(layer)));
                    }
                }
            }
        }
        // (A float depth image that holds its depths in a range is plain from here: its copies are read as depths.)
        let fed: Vec<Arc<Image>> = copies.iter().map(|c| c.1.target().clone()).chain(self.ms_inputs.iter().map(|m| m.1.target().clone())).collect();
        for img in &fed {
            self.set_depth_range(img, None);
            self.fed_back.push(img.id);
        }
        if copies.is_empty() {
            return;
        }
        self.stream.end_pass();
        for (key, view, input_layer) in copies {
            if let Some(copy) = view.snapshot(self.stream, input_layer) {
                self.view_snapshots.insert(key, copy);
            }
        }
    }

    /// Gives the sampled bindings the shader declares with an integer type that hold a view of a scaled format an integer copy of
    /// it (see `crate::scaled`; the open pass is ended: the caller resumes it).
    fn plan_scaled_ints(&mut self, pipe: &Pipeline, bp: usize) {
        let mut wanted: Vec<((u32, u32, u32), Arc<ImageView>, gpu::ViewDimension, bool)> = Vec::new();
        for g in &pipe.groups {
            for e in g.entries.iter().filter(|e| !e.pooled && matches!(e.kind, EntryKind::SampledImage | EntryKind::CombinedImageSampler)) {
                let key = (e.set, e.binding, e.element);
                if self.view_snapshots.contains_key(&key) {
                    continue;
                }
                let Some(gpu::BindingType::Texture { sample_type, view_dimension, .. }) = g.desc.entries.iter().find(|x| x.binding == e.slot).map(|x| x.ty) else {
                    continue;
                };
                let signed = match sample_type {
                    gpu::SampleType::Sint => true,
                    gpu::SampleType::Uint => false,
                    _ => continue,
                };
                if let Some((Some(view), _)) = self.bound_image(bp, e.set, e.binding, e.element) {
                    if view.info.is_scaled() {
                        wanted.push((key, view, view_dimension, signed));
                    }
                }
            }
        }
        if wanted.is_empty() {
            return;
        }
        self.stream.end_pass();
        for (key, view, dimension, signed) in wanted {
            if let Some(copy) = view.scaled_ints(self.stream, dimension, signed) {
                self.view_snapshots.insert(key, copy);
            }
        }
    }

    /// Gives the sampled bindings the shader reads as floats that hold a view of a ranged float depth image (`VK_EXT_depth_range_unrestricted`,
    /// see [`crate::depthrange`]) a copy of the depths the image holds (the open pass is ended: the caller resumes it): the image stores
    /// them in its range, which is not what the shader reads. An image that every binding of the draw reads that way keeps its range
    /// (`Exec::sync_peers` makes any other image that a shader binds not ranged: its depths are limited to 0 to 1 then).
    fn plan_depth_decodes(&mut self, pipe: &Pipeline, bp: usize) {
        self.decoded_depths.clear();
        let mut wanted: Vec<((u32, u32, u32), Arc<ImageView>)> = Vec::new();
        // The ranged images that are bound, and whether each binding of them can be given the copy.
        let mut bound: Vec<(u64, bool)> = Vec::new();
        for g in &pipe.groups {
            for e in g.entries.iter().filter(|e| !(e.pooled && !matches!(e.kind, EntryKind::BufferedStorageImage)) && matches!(e.kind, EntryKind::InputAttachment | EntryKind::SampledImage | EntryKind::CombinedImageSampler | EntryKind::StorageImage | EntryKind::BufferedStorageImage)) {
                let Some((Some(view), _)) = self.bound_image(bp, e.set, e.binding, e.element) else { continue };
                if !view.target().is_ranged() {
                    continue;
                }
                let key = (e.set, e.binding, e.element);
                // (A sampler that compares the depths takes the texture as a depth one: the copy is a float one.)
                let sampled_as_float = matches!(e.kind, EntryKind::SampledImage | EntryKind::CombinedImageSampler)
                    && g.desc.entries.iter().any(|x| x.binding == e.slot && matches!(x.ty, gpu::BindingType::Texture { sample_type: gpu::SampleType::Float | gpu::SampleType::UnfilterableFloat, .. }));
                let copied = sampled_as_float && view.has_depths() && !self.view_snapshots.contains_key(&key);
                if copied {
                    wanted.push((key, view.clone()));
                }
                match bound.iter_mut().find(|b| b.0 == view.target().id) {
                    Some(b) => b.1 &= copied,
                    None => bound.push((view.target().id, copied)),
                }
            }
        }
        if wanted.is_empty() {
            return;
        }
        self.stream.end_pass();
        for (key, view) in wanted {
            match view.depths(self.stream) {
                Some(copy) => {
                    self.view_snapshots.insert(key, copy);
                }
                None => bound.iter_mut().filter(|b| b.0 == view.target().id).for_each(|b| b.1 = false),
            }
        }
        self.decoded_depths = bound.into_iter().filter(|b| b.1).map(|b| b.0).collect();
    }

    /// Takes the copies of images that [`Exec::plan_image_feedback`] and [`Exec::plan_scaled_ints`] made for the draw in hand again
    /// when the commands recorded since they were made (`submissions` is the stream's count of submissions then) were submitted,
    /// as those of a tessellated draw are (they read back the size of the patches): the submission released the copies.
    fn retake_view_copies(&mut self, pipe: &Pipeline, submissions: u64) {
        if self.stream.submissions() != submissions {
            self.plan_image_feedback(pipe, 0);
            self.plan_scaled_ints(pipe, 0);
            self.plan_depth_decodes(pipe, 0);
            self.plan_bindless(pipe, 0);
        }
    }

    /// The copies of the layers of the sample `sample` of layer `layer` that the draw reads as input attachments while it
    /// renders to them (the open pass is ended: the caller continues the subpass in the pass of the target).
    fn snapshot_ms_inputs(&mut self, layer: u32, sample: u32) {
        if self.ms_inputs.is_empty() {
            return;
        }
        let (one_done, all_done) = (self.ms_snapped == Some((layer, sample)), self.ms_snapped_all == Some(layer));
        self.ms_snapped = Some((layer, sample));
        self.ms_snapped_all = Some(layer);
        if one_done && all_done {
            return;
        }
        self.stream.end_pass();
        for (key, view, all) in self.ms_inputs.clone() {
            if if all { all_done } else { one_done } {
                continue;
            }
            let copy = if all { view.snapshot_samples(self.stream, layer) } else { view.snapshot_sample(self.stream, layer, sample) };
            if let Some(copy) = copy {
                self.view_snapshots.insert(key, copy);
            }
        }
    }

    /// Takes the copies of the attachments the fragment shader of the draw reads as tile images (`VK_EXT_shader_tile_image`) for the
    /// draw of `layer`: each is a 2D array of the layers of the samples of the attachment, copied before any pass of the layer draws,
    /// so every pass (a sample each) reads the attachments as the draw found them. The open pass is ended when a copy is taken: the
    /// caller resumes it. The copies are added to the views of each pass by [`Exec::snapshot_dst`].
    fn snapshot_tiles(&mut self, pipe: &Pipeline, layer: u32) {
        self.tile_views.clear();
        let Some(spec) = pipe.groups.get(pipe.state_group as usize).filter(|s| s.dst.iter().any(|e| e.tile.is_some())) else { return };
        let Some(a) = self.rp.as_ref() else { return };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return };
        let mut wanted: Vec<(u32, Arc<ImageView>, Option<gpu::TextureAspect>)> = Vec::new();
        for e in &spec.dst {
            let Some(target) = e.tile else { continue };
            let depth = || sp.depth.and_then(|r| r.used()).and_then(|idx| a.views.get(idx)).cloned();
            match target {
                vk_shader::TileTarget::Color(location) => {
                    let found = sp.colors.iter().enumerate().find_map(|(i, r)| {
                        if crate::pipeline::Targets::slot_in(&a.locations, i)? as u32 != location {
                            return None;
                        }
                        a.views.get(r.used()?).cloned()
                    });
                    if let Some(view) = found {
                        wanted.push((e.slot, view, None));
                    }
                }
                vk_shader::TileTarget::Depth => {
                    if let Some(view) = depth().filter(|v| v.info.gpu.has_depth()) {
                        wanted.push((e.slot, view, Some(gpu::TextureAspect::DepthOnly)));
                    }
                }
                vk_shader::TileTarget::Stencil => {
                    if let Some(view) = depth().filter(|v| v.info.gpu.has_stencil()) {
                        wanted.push((e.slot, view, Some(gpu::TextureAspect::StencilOnly)));
                    }
                }
            }
        }
        if wanted.is_empty() {
            return;
        }
        self.stream.end_pass();
        for (slot, view, aspect) in wanted {
            if let Some(copy) = view.snapshot_samples_aspect(self.stream, layer, aspect) {
                self.tile_views.insert((crate::descriptor::DST_SET, slot, 0), copy);
            }
        }
    }

    /// Takes the copies of the attachments the fragment shader of a draw of `g` reads the destination of (the depth bounds test,
    /// logical operations and advanced blend operations: see `vk_shader::dst`), for the pass that renders to `layer`, `sample`
    /// and the targets of `group`, and says in `draw_dst` what the draw does with them. The open pass is ended when a copy is
    /// taken: the caller resumes it.
    fn snapshot_dst(&mut self, pipe: &Pipeline, g: &crate::pipeline::Graphics, layer: u32, sample: u32, group: u32) {
        use vk_shader::{DST_BOUNDS_ON, DST_COLOR_WORD, DST_DST_PREMULTIPLIED, DST_LOGIC_ON, DST_LOGIC_OP_SHIFT, DST_OVERLAP_SHIFT, DST_SRC_PREMULTIPLIED};
        self.draw_dst = [0; vk_shader::DST_WORDS as usize];
        self.dst_views.clear();
        self.dst_views.extend(self.tile_views.iter().map(|(k, v)| (*k, *v)));
        let Some(spec) = pipe.groups.get(pipe.state_group as usize).filter(|s| !s.dst.is_empty()) else { return };
        let Some(a) = self.rp.as_ref() else { return };
        let Some(sp) = a.rp.subpasses.get(a.subpass) else { return };
        let width = crate::pipeline::target_width(self.dev) as u32;
        // The attachment written through each fragment output location.
        let located: Vec<(u32, Arc<ImageView>)> = sp
            .colors
            .iter()
            .enumerate()
            .filter_map(|(i, r)| Some((crate::pipeline::Targets::slot_in(&a.locations, i)? as u32, a.views.get(r.used()?)?.clone())))
            .collect();
        let depth = sp.depth.and_then(|r| r.used()).and_then(|idx| a.views.get(idx)).cloned();
        let (d, blends) = (&self.dynamic, self.effective_blends(g));
        let logic = self.logic_op_now(g);
        let mut words = [0u32; vk_shader::DST_WORDS as usize];
        // The early fragment tests of the draw (the copies they test against are taken below).
        let early = self.draw_early;
        words[vk_shader::DST_EARLY_WORD as usize..][..3].copy_from_slice(&early);
        // The attachments to copy: the slot of the texture, the view, and the aspect of the copy (`None`: the color's own).
        let mut wanted: Vec<(u32, Arc<ImageView>, Option<TextureAspect>)> = Vec::new();
        for e in spec.dst.iter().filter(|e| e.tile.is_none()) {
            match e.location {
                None if e.stencil => {
                    let Some(view) = depth.as_ref().filter(|v| v.info.gpu.has_stencil()) else { continue };
                    if early[0] & vk_shader::DST_EARLY_STENCIL != 0 {
                        wanted.push((e.slot, view.clone(), Some(TextureAspect::StencilOnly)));
                    }
                }
                None => {
                    let Some(view) = depth.as_ref().filter(|v| v.info.gpu.has_depth()) else { continue };
                    let on = if g.dynamic.depth_bounds_test_enable { d.bounds_enable.unwrap_or(false) } else { g.static_bounds.is_some() };
                    let (min, max) = if g.dynamic.depth_bounds { d.bounds.unwrap_or((0.0, 1.0)) } else { g.static_bounds_range };
                    // (Depths are within 0 and 1: bounds that hold them all test nothing, unless the image holds others.)
                    let range = view.target().range();
                    let mut copy = early[0] & vk_shader::DST_EARLY_DEPTH != 0;
                    if on && (range.is_some() || min > 0.0 || max < 1.0) {
                        words[0] |= DST_BOUNDS_ON;
                        let stored = |d: f32| range.map_or(d, |r| r.store(d));
                        words[1] = stored(min).to_bits();
                        words[2] = stored(max).to_bits();
                        copy = true;
                    }
                    if copy {
                        wanted.push((e.slot, view.clone(), Some(TextureAspect::DepthOnly)));
                    }
                }
                Some(place) => {
                    // (The place of the target within its group: see `build_groups`.)
                    let loc = group * width + place;
                    let Some((_, view)) = located.iter().find(|(l, _)| *l == loc) else { continue };
                    let Some(Some(t)) = g.static_targets.get(loc as usize) else { continue };
                    let Some(class) = t.dst.filter(|_| t.has_output) else { continue };
                    // (The texture of a place is of one sample type: the targets of the others have a place of their own.)
                    let sample_type = match t.format.kind() {
                        gpu::FormatKind::Uint => gpu::SampleType::Uint,
                        gpu::FormatKind::Sint => gpu::SampleType::Sint,
                        _ => gpu::SampleType::UnfilterableFloat,
                    };
                    if !spec.desc.entries.iter().any(|b| b.binding == e.slot && matches!(b.ty, gpu::BindingType::Texture { sample_type: st, .. } if st == sample_type)) {
                        continue;
                    }
                    let Some(Some(b)) = blends.get(loc as usize) else { continue };
                    if b.mask & 0xf == 0 {
                        continue;
                    }
                    let word = if let Some(op) = logic.filter(|_| class != vk_shader::DstClass::Float) {
                        // (These operations do not read the destination.)
                        if matches!(op, VK_LOGIC_OP_CLEAR | VK_LOGIC_OP_COPY | VK_LOGIC_OP_COPY_INVERTED | VK_LOGIC_OP_SET) {
                            DST_LOGIC_ON | (op as u32 & 15) << DST_LOGIC_OP_SHIFT
                        } else {
                            wanted.push((e.slot, view.clone(), None));
                            DST_LOGIC_ON | (op as u32 & 15) << DST_LOGIC_OP_SHIFT
                        }
                    } else if b.enable && class != vk_shader::DstClass::Int && crate::pipeline::is_advanced_op(b.equation.colorBlendOp) {
                        let i = g.slot_attachment.get(loc as usize).copied().unwrap_or(loc as usize);
                        let (src, dst, overlap) = match d.blend_advanced.get(i).copied().flatten().filter(|_| g.dynamic.color_blend_advanced) {
                            Some(a) => (a.srcPremultiplied != 0, a.dstPremultiplied != 0, a.blendOverlap as u32),
                            None => g.static_advanced,
                        };
                        wanted.push((e.slot, view.clone(), None));
                        (b.equation.colorBlendOp - VK_BLEND_OP_ZERO_EXT + 1) as u32
                            | (overlap & 3) << DST_OVERLAP_SHIFT
                            | if src { DST_SRC_PREMULTIPLIED } else { 0 }
                            | if dst { DST_DST_PREMULTIPLIED } else { 0 }
                    } else if t.dual_in_shader && b.enable && class != vk_shader::DstClass::Int && crate::pipeline::reads_second_source(&b.equation) {
                        wanted.push((e.slot, view.clone(), None));
                        let q = &b.equation;
                        words[vk_shader::DST_DUAL_WORD as usize] = (q.srcColorBlendFactor as u32 & 31)
                            | (q.dstColorBlendFactor as u32 & 31) << 5
                            | (q.srcAlphaBlendFactor as u32 & 31) << 10
                            | (q.dstAlphaBlendFactor as u32 & 31) << 15
                            | (q.colorBlendOp as u32 & 7) << 20
                            | (q.alphaBlendOp as u32 & 7) << 23;
                        let constants = if g.dynamic.blend_constants { self.blend } else { g.static_blend_constants };
                        for (k, c) in constants.iter().enumerate() {
                            words[(DST_COLOR_WORD + 1) as usize + k] = (*c as f32).to_bits();
                        }
                        (1 | if t.no_alpha { 8 } else { 0 } | match class {
                            vk_shader::DstClass::Unorm => 2,
                            vk_shader::DstClass::Snorm => 4,
                            _ => 0,
                        }) << 28
                    } else {
                        continue;
                    };
                    words[(DST_COLOR_WORD + loc) as usize] = word;
                }
            }
        }
        self.draw_dst = words;
        if wanted.is_empty() {
            return;
        }
        self.stream.end_pass();
        for (slot, view, aspect) in wanted {
            if let Some(copy) = view.snapshot_sample_aspect(self.stream, layer, sample, aspect) {
                self.dst_views.insert((crate::descriptor::DST_SET, slot, 0), copy);
            }
        }
    }

    /// Records the buffers a draw uses in the open render pass's scope (after [`Exec::plan_buffer_scope`]).
    fn commit_scope(&mut self) {
        let serial = self.stream.pass_serial();
        if serial != self.scope_serial {
            self.scope.clear();
            self.scope_serial = serial;
        }
        self.scope_uses.clear();
        for (id, f) in std::mem::take(&mut self.pending_scope) {
            *self.scope.entry(id).or_insert(0) |= f;
            self.scope_uses.push((id, f));
        }
    }

    /// Copies the texels of the storage images `pipe` uses with atomics into buffers (outside a pass: an open pass is
    /// ended and the caller resumes it) that the draw or dispatch binds in their place. After it
    /// [`Exec::flush_image_mirrors`] copies the words back.
    ///
    /// The elements of an array of images that share one buffer (`GroupEntry::pooled`) are mirrored in it together.
    fn mirror_storage_images(&mut self, pipe: &Pipeline, bp: usize) {
        self.note_storage_writes(pipe, bp);
        let mut views: Vec<((u32, u32, u32), Arc<ImageView>)> = Vec::new();
        let mut pools: Vec<((u32, u32), Vec<(u32, Arc<ImageView>)>)> = Vec::new();
        let mut texel_pools: Vec<((u32, u32), Vec<(u32, Arc<crate::bufview::BufferView>)>)> = Vec::new();
        // The tensors of a pipeline that pools them (see `vk_shader::Robust::pooled_tensors`), and the bindings they are in.
        let mut tensors: Vec<((u32, u32, u32), Arc<crate::tensor::TensorView>, bool)> = Vec::new();
        let mut tensor_bindings: Vec<(u32, u32)> = Vec::new();
        self.pool_bases.clear();
        for g in &pipe.groups {
            for e in g.entries.iter().filter(|e| e.kind == EntryKind::Tensor && e.pooled) {
                if !tensor_bindings.contains(&(e.set, e.binding)) {
                    tensor_bindings.push((e.set, e.binding));
                }
                if let Some(view) = self.bound_tensor(bp, e.set, e.binding, e.element) {
                    tensors.push(((e.set, e.binding, e.element), view, e.writable));
                }
            }
            // (A mutable binding holds a texel buffer in some elements only: `bound_texel` finds none in the others.)
            for e in g.entries.iter().filter(|e| e.kind == EntryKind::BufferedTexelBuffer && e.pooled) {
                let Some(view) = self.bound_texel(bp, e.set, e.binding, e.element) else { continue };
                match texel_pools.iter_mut().find(|(k, _)| *k == (e.set, e.binding)) {
                    Some((_, elements)) => elements.push((e.element, view)),
                    None => texel_pools.push(((e.set, e.binding), vec![(e.element, view)])),
                }
            }
            for e in g.entries.iter().filter(|e| e.kind == EntryKind::BufferedStorageImage) {
                let Some((Some(view), _)) = self.bound_image(bp, e.set, e.binding, e.element) else { continue };
                if !e.pooled {
                    views.push(((e.set, e.binding, e.element), view));
                    continue;
                }
                // (A mutable binding holds an image of another type in some elements: those are not the shader's.)
                if !self.holds_storage_image(bp, e.set, e.binding, e.element) {
                    continue;
                }
                match pools.iter_mut().find(|(k, _)| *k == (e.set, e.binding)) {
                    Some((_, elements)) => elements.push((e.element, view)),
                    None => pools.push(((e.set, e.binding), vec![(e.element, view)])),
                }
            }
        }
        if views.is_empty() && pools.is_empty() && texel_pools.is_empty() && tensor_bindings.is_empty() {
            return;
        }
        self.stream.end_pass();
        if !tensor_bindings.is_empty() {
            self.mirror_tensor_pool(tensors, &tensor_bindings);
        }
        // (Two views of one subresource, of other formats of the same size, are the same texels. WebGPU does not bind a buffer writable twice: the
        // second has a copy of its own and a copy of the texels as they were, and what it changed goes into the first's before that goes back.)
        let mut made: Vec<((u64, u32, u32, u32), (BufferId, u64))> = Vec::new();
        for (key, view) in views {
            let subresource = view.mirror_key();
            let first = made.iter().find(|m| m.0 == subresource).map(|m| m.1);
            let Some(m) = view.mirror(self.stream) else { continue };
            self.snapshots.insert(key, (m.buffer, m.bytes));
            match first {
                Some((into, bytes)) => {
                    let Some(base) = view.mirror(self.stream) else { continue };
                    self.mirror_merges.push((base.buffer, m.buffer, into, bytes / 4));
                }
                None => {
                    made.push((subresource, (m.buffer, m.bytes)));
                    // (A view of the same texels the shader stores to as a storage texture, of the format's own alias: what it stores goes into the copy
                    // before that goes back, as the stores of another copy do.)
                    let aliases: Vec<Arc<ImageView>> = pipe.groups.iter().flat_map(|g| g.entries.iter()).filter(|e| e.kind == EntryKind::StorageImage)
                        .filter_map(|e| self.bound_image(bp, e.set, e.binding, e.element).and_then(|(v, _)| v))
                        .filter(|v| v.mirror_key() == subresource && v.target().id != subresource.0)
                        .collect();
                    if m.offset == 0 && !aliases.is_empty() {
                        self.stream.end_pass();
                        let usage = buffer_usage::COPY_SRC | buffer_usage::COPY_DST | buffer_usage::STORAGE;
                        let base = self.stream.temp_buffer("vk mirror snapshot", m.bytes, usage);
                        self.stream.command(Command::CopyBufferToBuffer { src: m.buffer, src_offset: 0, dst: base, dst_offset: 0, size: m.bytes });
                        for alias in aliases {
                            self.alias_pending.retain(|i| i.id != alias.target().id);
                            self.mirror_alias_merges.push((alias, base, m.buffer, m.bytes, m.pitch, m.size));
                        }
                    }
                    self.image_pending.push(m);
                }
            }
        }
        for ((set, binding), elements) in pools {
            self.mirror_pool(set, binding, elements);
        }
        for ((set, binding), elements) in texel_pools {
            self.mirror_texel_pool(set, binding, elements);
        }
    }

    /// Copies the bytes of the tensors a pipeline pools (`tensors`: the descriptor, its view, whether the shader may write it) into the pool
    /// buffer they share, each into a part of its own at a multiple of 16 bytes, in the order of the descriptors (the first starts at the first
    /// word of the buffer). The buffer is the snapshot of the first element of each binding of `bindings`, which the bind group binds for all of
    /// them; the state record after a tensor's gives the word its part starts at ([`Exec::state_slot`]). A tensor bound by several descriptors
    /// has one part, and the ones the buffer has no more room for (WebGPU binds so many bytes of a buffer) read as tensors that are not bound.
    /// The parts of the tensors a shader may write come back by [`Exec::flush_writebacks`] when it is done.
    fn mirror_tensor_pool(&mut self, tensors: Vec<((u32, u32, u32), Arc<crate::tensor::TensorView>, bool)>, bindings: &[(u32, u32)]) {
        let limit = u64::from(self.dev.adapter.limits().max_storage_buffer_binding_size) & !255;
        // The part of each distinct buffer: the buffer, its place in the pool, its bytes and whether a descriptor may write it.
        let mut parts: Vec<(Arc<Buffer>, u64, u64, bool)> = Vec::new();
        let mut end = 0u64;
        for (key, view, writable) in tensors {
            let buffer = view.tensor.buffer();
            if let Some(part) = parts.iter_mut().find(|p| p.0.id == buffer.id) {
                part.3 |= writable;
                self.pool_bases.insert(key, (part.1 / 4) as u32);
                continue;
            }
            let bytes = buffer.gpu_size() & !3;
            if bytes == 0 || buffer.gpu().is_none() {
                continue;
            }
            let next = end + bytes.next_multiple_of(16);
            if next > limit {
                diag(&format!("set {} binding {}: the tensors of the pipeline do not fit one buffer together; the others read as unbound", key.0, key.1));
                continue;
            }
            self.pool_bases.insert(key, (end / 4) as u32);
            parts.push((buffer.clone(), end, bytes, writable));
            end = next;
        }
        if parts.is_empty() {
            return;
        }
        let pool = self.stream.scratch_buffer("vk tensor pool", end, buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
        for (buffer, offset, bytes, writable) in parts {
            let Some(src) = buffer.gpu() else { continue };
            self.stream.command(Command::CopyBufferToBuffer { src, src_offset: 0, dst: pool, dst_offset: offset, size: bytes });
            if writable {
                self.writebacks.push((pool, offset, buffer, 0, bytes));
            }
        }
        // (The bind group of a stage's own pass binds the pool for the first descriptor it names, whichever binding that is.)
        for &(set, binding) in bindings {
            self.snapshots.insert((set, binding, 0), (pool, end));
        }
    }

    /// [`Exec::mirror_pool`] for the views of an array of storage texel buffers that share one buffer (`GroupEntry::pooled`): the bytes of
    /// each view are copied from its buffer into a part of the pool (at a multiple of 256 bytes, in the order of the elements) and come
    /// back by [`Exec::flush_writebacks`] when the shader is done. The elements the pool has no more room for read as views that are
    /// not bound.
    fn mirror_texel_pool(&mut self, set: u32, binding: u32, elements: Vec<(u32, Arc<crate::bufview::BufferView>)>) {
        let limit = u64::from(self.dev.adapter.limits().max_storage_buffer_binding_size) & !255;
        // The ranges of each element's buffer the elements reach: elements that overlap share their bytes in the pool, as they share them in
        // the buffer (a write through one is read through another, and each part goes back to the buffer once).
        let mut ranges: Vec<(u64, Arc<Buffer>, u64, u64)> = Vec::new();
        let mut views: Vec<(u32, Arc<crate::bufview::BufferView>, u64)> = Vec::new();
        for (element, view) in elements {
            // (The size a view is bound with when its buffer is not pooled: see `bind_group`.)
            let reach = view.buffer.gpu_size().saturating_sub(view.offset);
            let bytes = (u64::from(view.texels) * u64::from(view.info.texel_bytes)).max(4).next_multiple_of(4).min(reach & !3);
            if bytes == 0 {
                continue;
            }
            ranges.push((view.buffer.id, view.buffer.clone(), view.offset, bytes));
            views.push((element, view, bytes));
        }
        // (Only what overlaps is one part: what lies between two views goes back to the buffer as a descriptor of another kind wrote it.)
        ranges.sort_by_key(|r| (r.0, r.2 % 4, r.2));
        let mut merged: Vec<(u64, Arc<Buffer>, u64, u64)> = Vec::new();
        for r in ranges {
            match merged.last_mut().filter(|m| m.0 == r.0 && m.2 % 4 == r.2 % 4 && r.2 <= m.2 + m.3) {
                Some(m) => m.3 = m.3.max(r.2 + r.3 - m.2),
                None => merged.push(r),
            }
        }
        let ranges = merged;
        let mut places: Vec<(u64, u64, u64, u64)> = Vec::new();
        let mut end = 0u64;
        for (id, _, start, bytes) in &ranges {
            let next = end + bytes.next_multiple_of(256);
            if next > limit {
                diag(&format!("set {set} binding {binding}: the texel buffers of the array do not fit one buffer together; the others read as unbound"));
                continue;
            }
            places.push((*id, *start, *bytes, end));
            end = next;
        }
        if places.is_empty() {
            return;
        }
        let pool = self.stream.scratch_buffer("vk texel buffer pool", end, buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
        for (id, buffer, start, bytes) in ranges {
            let Some(&(_, _, _, at)) = places.iter().find(|p| p.0 == id && p.1 == start) else { continue };
            let Some(src) = buffer.gpu() else { continue };
            self.stream.command(Command::CopyBufferToBuffer { src, src_offset: start, dst: pool, dst_offset: at, size: bytes });
            self.writebacks.push((pool, at, buffer, start, bytes));
        }
        for (element, view, _) in views {
            let Some(&(_, start, _, at)) = places.iter().find(|p| p.0 == view.buffer.id && p.1 <= view.offset && (view.offset - p.1) % 4 == 0 && view.offset < p.1 + p.2) else { continue };
            self.pool_bases.insert((set, binding, element), ((at + view.offset - start) / 4) as u32);
        }
        self.snapshots.insert((set, binding, 0), (pool, end));
    }

    /// Copies the texels of `elements` (the views bound to elements of the array of storage images `(set, binding)`) into one buffer,
    /// each into a part of its own at a multiple of 256 bytes, in the order of the elements (the first starts at the first word of the
    /// buffer). The buffer is the snapshot of the array's first element, which the bind group binds for all of them; each element's
    /// record has the word its part starts at ([`Exec::pooled_record`]). The elements the buffer has no more room for (WebGPU binds
    /// so many bytes of a buffer) read as images that are not bound.
    fn mirror_pool(&mut self, set: u32, binding: u32, elements: Vec<(u32, Arc<ImageView>)>) {
        let limit = u64::from(self.dev.adapter.limits().max_storage_buffer_binding_size) & !255;
        let mut parts: Vec<(u32, Arc<ImageView>, u64)> = Vec::new();
        let mut end = 0u64;
        // (Elements that view one subresource share its texels, as they do in the image: a write through one is read through another, and it
        // goes back once.)
        let mut same: Vec<(u32, u64)> = Vec::new();
        for (element, view) in elements {
            let Some(bytes) = view.mirror_bytes() else { continue };
            let is_same = |p: &&(u32, Arc<ImageView>, u64)| p.1.target().id == view.target().id && p.1.base_mip == view.base_mip && p.1.base_layer == view.base_layer && p.1.layer_count == view.layer_count;
            if let Some(p) = parts.iter().find(is_same) {
                same.push((element, p.2));
                continue;
            }
            let next = end + bytes.next_multiple_of(256);
            if next > limit {
                diag(&format!("set {set} binding {binding}: the images of the array do not fit one buffer together; the others read as unbound"));
                continue;
            }
            parts.push((element, view, end));
            end = next;
        }
        if parts.is_empty() {
            return;
        }
        let pool = self.stream.scratch_buffer("vk image mirror pool", end, buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST);
        for (element, view, offset) in parts {
            if let Some(m) = view.mirror_in(self.stream, pool, offset) {
                self.pool_bases.insert((set, binding, element), (offset / 4) as u32);
                self.image_pending.push(m);
            }
        }
        for (element, offset) in same {
            self.pool_bases.insert((set, binding, element), (offset / 4) as u32);
        }
        self.snapshots.insert((set, binding, 0), (pool, end));
    }

    /// Whether the descriptor `(set, binding, element)` bound for `bp` holds a storage image now (a mutable binding holds a descriptor
    /// of one type at a time).
    fn holds_storage_image(&self, bp: usize, set: u32, binding: u32, element: u32) -> bool {
        let Some(bound) = self.sets[bp].get(set as usize).and_then(|b| b.as_ref()) else { return false };
        let Some((bi, _)) = bound.set.layout.find(binding) else { return false };
        lock(&bound.set.data).type_at(&bound.set.layout, bi, element as usize) == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
    }

    /// Copies the images mirrored for the last draw or dispatch back from their buffers, and the aliases that were
    /// written back to their images.
    fn flush_image_mirrors(&mut self) {
        if self.image_pending.is_empty() && self.alias_pending.is_empty() && self.tensor_pending.is_empty() && self.mirror_merges.is_empty() && self.mirror_alias_merges.is_empty() {
            return;
        }
        self.stream.end_pass();
        for tensor in std::mem::take(&mut self.tensor_pending) {
            if let Some(backing) = tensor.image_backing() {
                let size = tensor.buffer().gpu_size().min(backing.gpu_size());
                self.copy_buffer(tensor.buffer(), &backing, &[VkBufferCopy { srcOffset: 0, dstOffset: 0, size }]);
                backing.mark_host_dirty();
            }
        }
        for (alias, base, into, bytes, pitch, size) in std::mem::take(&mut self.mirror_alias_merges) {
            let Some(texture) = alias.target().tex() else { continue };
            let usage = buffer_usage::COPY_SRC | buffer_usage::COPY_DST | buffer_usage::STORAGE;
            let stored = self.stream.temp_buffer("vk mirror alias", bytes, usage);
            self.stream.command(Command::CopyTextureToBuffer {
                src: TextureCopy { texture, mip_level: alias.base_mip, origin: Origin3d { x: 0, y: 0, z: if alias.target().image_type == VK_IMAGE_TYPE_3D { 0 } else { alias.base_layer } }, aspect: TextureAspect::All },
                dst: BufferCopy { buffer: stored, offset: 0, bytes_per_row: pitch, rows_per_image: size.height },
                size,
            });
            transfer::merge_words(self.dev, self.stream, base, stored, into, bytes / 4);
            // (This copy has what the alias stored: the alias is no writer of its own after this.)
            self.peer_merges.retain(|m| !m.images.iter().any(|i| Arc::ptr_eq(i, alias.target())));
        }
        for (base, other, into, words) in std::mem::take(&mut self.mirror_merges) {
            transfer::merge_words(self.dev, self.stream, base, other, into, words);
        }
        for m in std::mem::take(&mut self.image_pending) {
            m.write_back(self.stream);
            // (What holds the image beside its texture, the slices of a 3D image a view stores to, the pages of a sparse image, the memory of a
            // linear one, took it before the mirror came back.)
            self.linear_out(&m.image);
        }
        for merge in std::mem::take(&mut self.peer_merges) {
            self.merge_peers(merge);
        }
        for img in std::mem::take(&mut self.alias_pending) {
            self.linear_out(&img);
            self.discard_image_writes(&img, None);
        }
    }

    /// The texels of the peers of `img` (its aliases and the images bound to its memory: see [`crate::resource::PeerGroup`])
    /// are copied into its texture when another peer wrote them since (outside a pass: an open pass is ended and the
    /// caller resumes it).
    pub(crate) fn peer_in(&mut self, img: &Arc<Image>) {
        let Some(group) = img.peer_group() else { return };
        let (generation, writer) = group.state();
        if img.seen() == generation {
            return;
        }
        img.set_seen(generation);
        let Some(from) = writer.filter(|w| !Arc::ptr_eq(w, img)) else { return };
        self.stream.end_pass();
        self.copy_whole(&from, img);
        img.note_rounded_depth(false);
    }

    /// Texels copied into the depth of `dst` (the aspects of the regions): they hold the format's steps (see `Image::holds_rounded_depth`).
    fn note_copied_depth(dst: &Image, aspects: impl Iterator<Item = VkImageAspectFlags>) {
        if aspects.into_iter().any(|a| a & VK_IMAGE_ASPECT_DEPTH_BIT != 0) {
            dst.note_rounded_depth(false);
        }
    }

    /// `img` was written: its texels are the ones its peers copy from now on.
    fn peer_out(&mut self, img: &Arc<Image>) {
        if let Some(group) = img.peer_group() {
            group.wrote(img);
        }
    }

    /// Every texel of `from` into `to`, two images of one shape and texel size (the copy goes through the bytes when the
    /// formats differ, packed formats included).
    fn copy_whole(&mut self, from: &Arc<Image>, to: &Arc<Image>) {
        // Sparse images that are bound to the same memory in some parts only share those.
        if let Some(parts) = to.shared_parts() {
            for part in parts {
                for (r, _) in crate::sparse_bind::part_regions(from, &part, 0) {
                    let region = VkImageCopy { srcSubresource: r.imageSubresource, srcOffset: r.imageOffset, dstSubresource: r.imageSubresource, dstOffset: r.imageOffset, extent: r.imageExtent };
                    self.copy_image(from, to, &region);
                }
            }
            return;
        }
        let three = from.image_type == VK_IMAGE_TYPE_3D;
        for mip in 0..from.mip_levels {
            let (w, h, d) = from.mip_extent(mip);
            let sub = VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: mip, baseArrayLayer: 0, layerCount: if three { 1 } else { from.array_layers } };
            let region = VkImageCopy { srcSubresource: sub, srcOffset: VkOffset3D { x: 0, y: 0, z: 0 }, dstSubresource: sub, dstOffset: VkOffset3D { x: 0, y: 0, z: 0 }, extent: VkExtent3D { width: w, height: h, depth: d } };
            self.copy_image(from, to, &region);
        }
    }

    /// The tensors `pipe` binds that alias an image take the bytes the image's packed buffer holds, and the ones a shader writes give
    /// them back after the draw or dispatch ([`Exec::flush_image_mirrors`]). (The image's texture and its buffer are kept equal by
    /// [`Exec::linear_in`] and [`Exec::linear_out`].)
    fn sync_tensor_links(&mut self, pipe: &Pipeline, bp: usize) {
        for g in &pipe.groups {
            for e in g.entries.iter().filter(|e| e.kind == EntryKind::Tensor) {
                let Some(view) = self.bound_tensor(bp, e.set, e.binding, e.element) else { continue };
                let tensor = view.tensor.clone();
                self.sync_tensor_link(&tensor, e.writable);
            }
        }
    }

    /// The images with peers that `pipe` binds (and whether the shaders write them) are brought up to date; the ones a
    /// shader writes become the writer after the draw or dispatch ([`Exec::flush_image_mirrors`]).
    fn sync_peers(&mut self, pipe: &Pipeline, bp: usize) {
        fn collect(view: &ImageView, writes: bool, out: &mut Vec<(Arc<Image>, bool)>) {
            if view.planes.is_empty() {
                let img = view.target();
                if img.peer_group().is_some() || img.linear_backing().is_some() || img.block_link().is_some() || img.has_raw_levels() || img.twin_of().is_some() || img.slab_link().is_some() || img.is_ranged() || img.zero_blocks_pending() || (writes && img.has_unbound_parts()) {
                    out.push((img.clone(), writes));
                }
            }
            for p in &view.planes {
                collect(p, writes, out);
            }
        }
        let mut images: Vec<(Arc<Image>, bool)> = Vec::new();
        for g in &pipe.groups {
            for e in g.entries.iter().filter(|e| matches!(e.kind, EntryKind::InputAttachment | EntryKind::SampledImage | EntryKind::CombinedImageSampler | EntryKind::StorageImage | EntryKind::BufferedStorageImage)) {
                if let Some((Some(view), _)) = self.bound_image(bp, e.set, e.binding, e.element) {
                    // (A storage image bound as a buffer is a copy of the image itself, not of the alias of the view's format.)
                    if e.kind == EntryKind::BufferedStorageImage {
                        let img = view.mirror_target().clone();
                        if !images.iter().any(|(i, _)| Arc::ptr_eq(i, &img)) {
                            images.push((img, true));
                        }
                        continue;
                    }
                    collect(&view, e.kind == EntryKind::StorageImage, &mut images);
                }
            }
        }
        self.sync_tensor_links(pipe, bp);
        for (img, writes) in &images {
            // (A shader reads the depth a ranged image stores as it is, which is not the depth: the image is not ranged from here,
            // unless the shader reads copies of its depths.)
            if !self.decoded_depths.contains(&img.id) {
                self.set_depth_range(img, None);
            }
            self.linear_in(img);
            if *writes && !self.alias_pending.iter().any(|p| Arc::ptr_eq(p, img)) {
                self.alias_pending.push(img.clone());
            }
        }
        // Each peer a shader stores to ends up with its own stores only: when it stores to several peers of one group (an
        // image viewed as two formats, a part of it written through each view), the texels they had are kept to merge the
        // stores afterwards.
        let mut written: Vec<(Arc<crate::resource::PeerGroup>, Vec<Arc<Image>>)> = Vec::new();
        for (img, _) in images.iter().filter(|(_, writes)| *writes) {
            let Some(group) = img.peer_group() else { continue };
            match written.iter_mut().find(|(g, _)| Arc::ptr_eq(g, &group)) {
                Some((_, list)) => {
                    if !list.iter().any(|i| Arc::ptr_eq(i, img)) {
                        list.push(img.clone());
                    }
                }
                None => written.push((group, vec![img.clone()])),
            }
        }
        for (_, list) in written {
            if list.len() > 1 && list.iter().all(|i| Self::peer_mergeable(i)) {
                let (_, bytes) = peer_levels(&list[0]);
                self.stream.end_pass();
                let base = self.stream.temp_buffer("vk peer snapshot", bytes, buffer_usage::COPY_SRC | buffer_usage::COPY_DST | buffer_usage::STORAGE);
                self.peer_transfer(&list[0], base, true);
                self.peer_merges.push(PeerMerge { images: list, base, bytes });
            }
        }
    }

    /// Whether the texels of `img` can be merged with those of its peers by their bytes: a color image of one sample whose
    /// texture holds them as they are, small enough for a shader to read as a buffer.
    fn peer_mergeable(img: &Arc<Image>) -> bool {
        img.tex().is_some()
            && img.samples == 1
            && img.shared_parts().is_none()
            && img.blocks.is_none()
            && img.planes.is_empty()
            && !img.info.is_depth_stencil()
            && !img.info.is_compressed()
            && transfer::packed_plane_of(img, VK_IMAGE_ASPECT_COLOR_BIT).is_none()
            && peer_levels(img).1 <= 64 << 20
    }

    /// All the texels of `img` into (`to_buffer`) or from the buffer `tmp`, level after level (see [`peer_levels`]).
    fn peer_transfer(&mut self, img: &Arc<Image>, tmp: BufferId, to_buffer: bool) {
        let Some(texture) = img.tex() else { return };
        for l in peer_levels(img).0 {
            let at = TextureCopy { texture, mip_level: l.mip, origin: Origin3d { x: 0, y: 0, z: 0 }, aspect: formats::aspect(VK_IMAGE_ASPECT_COLOR_BIT) };
            let through = BufferCopy { buffer: tmp, offset: l.offset, bytes_per_row: l.row_bytes, rows_per_image: l.size.height };
            self.stream.command(if to_buffer { Command::CopyTextureToBuffer { src: at, dst: through, size: l.size } } else { Command::CopyBufferToTexture { src: through, dst: at, size: l.size } });
        }
    }

    /// The peers a draw or dispatch wrote take each other's stores: `merge.images` all end with the texels of the
    /// first one plus what the others changed.
    fn merge_peers(&mut self, merge: PeerMerge) {
        let usage = buffer_usage::COPY_SRC | buffer_usage::COPY_DST | buffer_usage::STORAGE;
        let merged = self.stream.temp_buffer("vk peer merge", merge.bytes, usage);
        self.peer_transfer(&merge.images[0], merged, true);
        for other in &merge.images[1..] {
            let tmp = self.stream.temp_buffer("vk peer merge", merge.bytes, usage);
            self.peer_transfer(other, tmp, true);
            transfer::merge_words(self.dev, self.stream, merge.base, tmp, merged, merge.bytes / 4);
        }
        for img in &merge.images {
            self.peer_transfer(img, merged, false);
        }
    }

    /// The state record of an element of an array of storage images or storage texel buffers that share a buffer: [`Exec::mirror_record`]
    /// with the word of the buffer its texels start at. An element with no part of the buffer reads as an image that is not bound.
    fn pooled_record(&self, bp: usize, set: u32, binding: u32, element: u32) -> [u8; SAMPLER_STATE_BYTES as usize] {
        match self.pool_bases.get(&(set, binding, element)) {
            Some(&base) => sampler_state::with_pool_base(self.mirror_record(bp, set, binding, element), base),
            None => sampler_state::with_storage_codec(sampler_state::storage_image_record(0, 0, 0, 0), ""),
        }
    }

    /// The state record of a storage image mirrored in a buffer: the size of the mirrored subresource and its row pitch.
    fn mirror_record(&self, bp: usize, set: u32, binding: u32, element: u32) -> [u8; SAMPLER_STATE_BYTES as usize] {
        if let Some(v) = self.bound_texel(bp, set, binding, element) {
            let width = crate::bufview::MIRROR_WIDTH;
            let record = sampler_state::storage_image_record(v.texels, v.texels.div_ceil(width), v.texels, width * v.info.texel_bytes);
            return sampler_state::with_storage_codec(record, formats::storage_codec_name(&v.info));
        }
        // (A null descriptor has no format: the codec the record names is none, so that a shader without a format reads zeros
        // from it, alpha included.)
        let Some((Some(view), _)) = self.bound_image(bp, set, binding, element) else {
            return sampler_state::with_storage_codec(sampler_state::storage_image_record(0, 0, 0, 0), "");
        };
        let img = view.mirror_target();
        let (w, h, d) = img.mip_extent(view.base_mip);
        let layers = if img.image_type == VK_IMAGE_TYPE_3D { d } else { view.shown_layers().1 };
        let height = if img.image_type == VK_IMAGE_TYPE_1D { 1 } else { h };
        let pitch = (w * img.info.texel_bytes).next_multiple_of(256);
        // (A multisampled image: the layers are its sample layers, and the sample count is in the low bits of the pitch.)
        let record = if img.samples > 1 {
            sampler_state::storage_image_record(w, height, layers * img.samples, pitch | img.samples)
        } else {
            sampler_state::storage_image_record(w, height, layers, pitch)
        };
        // (A view may name other texels of the same size than its image's: the mirror holds the image's bytes, which the view reads as its own.)
        sampler_state::with_storage_codec(record, formats::storage_codec_name(if view.info.texel_bytes == img.info.texel_bytes { &view.info } else { &img.info }))
    }

    /// Copies the storage texel buffers written since the last call back to their buffers.
    fn flush_texel_writes(&mut self) {
        if self.texel_pending.is_empty() {
            return;
        }
        self.stream.end_pass();
        for v in std::mem::take(&mut self.texel_pending) {
            v.write_back(self.stream);
        }
    }

    /// The buffer descriptor `(set, binding, element)` bound for `bp`: the buffer, where its range starts (the dynamic offset
    /// included) and how many bytes of it exist (the range clipped to the buffer).
    fn bound_buffer_range(&self, set: u32, bp: usize, binding: u32, element: u32) -> Option<(Arc<crate::resource::Buffer>, u64, u64)> {
        let bound = self.sets[bp].get(set as usize).and_then(|b| b.as_ref())?;
        let dyn_offset = bound.dynamic_offset(binding, element);
        let (bi, _) = bound.set.layout.find(binding)?;
        let data = lock(&bound.set.data);
        match data.slots.get(bi).and_then(|s| s.get(element as usize)) {
            Some(crate::descriptor::Descriptor::Buffer { buffer, offset, range }) => {
                let avail = buffer.size.saturating_sub(offset + dyn_offset);
                let len = if *range == VK_WHOLE_SIZE { avail } else { (*range).min(avail) };
                Some((buffer.clone(), offset + dyn_offset, len))
            }
            _ => None,
        }
    }

    /// The bytes of the buffer descriptor `(set, binding, element)` bound for `bp` that exist: the range clipped to the buffer
    /// (a robust pipeline reads zeros past them).
    fn buffer_bytes(&self, set: u32, bp: usize, binding: u32, element: u32) -> u64 {
        if let Some((_, _, len)) = self.bound_buffer_range(set, bp, binding, element) {
            return len;
        }
        let Some(bound) = self.sets[bp].get(set as usize).and_then(|b| b.as_ref()) else { return 0 };
        let Some((bi, _)) = bound.set.layout.find(binding) else { return 0 };
        let data = lock(&bound.set.data);
        match data.slots.get(bi).and_then(|s| s.get(element as usize)) {
            Some(crate::descriptor::Descriptor::Inline(bytes)) => bytes.len() as u64,
            _ => 0,
        }
    }

    /// The state record of a buffer a robust pipeline reads: the words that hold any byte of the range (`x`) and the range in
    /// bytes (`z`).
    fn buffer_record(&self, set: u32, bp: usize, binding: u32, element: u32) -> [u8; SAMPLER_STATE_BYTES as usize] {
        let len = self.buffer_bytes(set, bp, binding, element);
        sampler_state::storage_image_record(range_words(len), 0, range_bytes(len), 0)
    }

    /// The state record of a storage buffer spread over `windows` windows (see `crate::windows`): the words of the range the windows hold
    /// (`x`), the words of the first window before the range starts (`y`), and the low bits of the range's bytes (`z`: the bytes of its
    /// last word, which the stores keep to).
    fn window_record(&self, set: u32, bp: usize, binding: u32, element: u32, windows: u32) -> [u8; SAMPLER_STATE_BYTES as usize] {
        let Some((_, offset, len)) = self.bound_buffer_range(set, bp, binding, element) else { return sampler_state::storage_image_record(0, 0, 0, 0) };
        let (plan, len) = self.dev.windows.cover(offset, len, windows);
        sampler_state::storage_image_record(range_words(len), (plan.phase / 4) as u32, (len % (1 << 30)) as u32, 0)
    }

    /// The state record of a buffer a pipeline reads from the arena: the words that exist, and the word of the arena they start at.
    fn arena_record(&self, set: u32, bp: usize, binding: u32, element: u32) -> [u8; SAMPLER_STATE_BYTES as usize] {
        // (An inline uniform block is in the arena as a copy of its bytes.)
        if let Some(&(at, len)) = self.bda_inline.get(&(set, binding)).filter(|_| element == 0) {
            return sampler_state::storage_image_record(range_words(len), (at / 4).min(i32::MAX as u64) as u32, range_bytes(len), 0);
        }
        let Some((buffer, offset, len)) = self.bound_buffer_range(set, bp, binding, element) else { return sampler_state::storage_image_record(0, 0, 0, 0) };
        // (A buffer without an address is in the arena only as a copy `stage_buffers` made: else nothing of it exists to the shader.)
        let start = match (buffer.device_address(), self.bda_staged.get(&buffer.id)) {
            (Some(address), _) => address.wrapping_sub(crate::bda::BDA_BASE),
            (None, Some(&staged)) => staged,
            (None, None) => return sampler_state::storage_image_record(0, 0, 0, 0),
        }
        .wrapping_add(offset);
        sampler_state::storage_image_record(range_words(len), (start / 4).min(i32::MAX as u64) as u32, range_bytes(len), 0)
    }

    /// The sampler state record of the descriptor `(set, binding, element)` bound for `bp`.
    fn sampler_record(&self, pipe: &Pipeline, bp: usize, set: u32, binding: u32, element: u32) -> [u8; SAMPLER_STATE_BYTES as usize] {
        if let Some(v) = self.bound_texel(bp, set, binding, element) {
            return sampler_state::texel_buffer_record(Some(&v));
        }
        match self.bound_image(bp, set, binding, element) {
            Some((view, mut sampler)) => {
                // A separate sampled image takes the state of the sampler the shader samples it with.
                if sampler.is_none() {
                    if let Some(p) = pipe.sampler_pairs.iter().find(|p| p.texture == (set, binding)) {
                        // (The element of the sampler binding the shader pairs this element with, else the same one.)
                        let paired = pipe.element_pairs.iter().find(|e| e.texture == (set, binding, element) && (e.sampler.0, e.sampler.1) == p.sampler);
                        let at = match paired {
                            Some(e) => e.sampler.2,
                            None if self.sampler_count(bp, p.sampler.0, p.sampler.1) > 1 => element,
                            None => 0,
                        };
                        sampler = self.bound_image(bp, p.sampler.0, p.sampler.1, at).and_then(|(_, s)| s);
                    }
                }
                sampler_state::record(view.as_deref(), sampler.as_deref())
            }
            None => sampler_state::record(None, None),
        }
    }

    /// The sampler state record of a texture sampled with the sampler of `p`.
    fn pair_record(&self, bp: usize, p: &vk_shader::PairState) -> [u8; SAMPLER_STATE_BYTES as usize] {
        let (t, s) = (p.texture, p.sampler);
        let view = self.bound_image(bp, t.0, t.1, t.2).and_then(|(v, _)| v);
        // (A combined image sampler's immutable sampler comes with the sampler binding.)
        let sampler = self.bound_image(bp, s.0, s.1, s.2).and_then(|(_, smp)| smp);
        sampler_state::record(view.as_deref(), sampler.as_deref())
    }

    /// The array length of the descriptor `(set, binding)` bound for `bp`.
    fn sampler_count(&self, bp: usize, set: u32, binding: u32) -> usize {
        let Some(bound) = self.sets[bp].get(set as usize).and_then(|b| b.as_ref()) else { return 0 };
        let Some((bi, _)) = bound.set.layout.find(binding) else { return 0 };
        let data = lock(&bound.set.data);
        data.slots.get(bi).map_or(0, |s| s.len())
    }

    /// Which float-sampled entries of `pipe` are bound to textures WebGPU can only read unfiltered (see
    /// [`Pipeline::binding_variant`]).
    fn unfilterable_mask(&self, pipe: &Pipeline, bp: usize) -> u64 {
        let features = self.dev.physical.features;
        let (mut mask, mut j) = (0u64, 0usize);
        for g in &pipe.groups {
            for e in g.entries.iter().filter(|e| e.float_sampled) {
                if j < 64 {
                    if let Some((Some(v), _)) = self.bound_image(bp, e.set, e.binding, e.element) {
                        if crate::formats::unfilterable_float(v.info.gpu, features) {
                            mask |= 1 << j;
                        }
                    }
                }
                j += 1;
            }
        }
        mask
    }

    /// The push constant / state slot for the current push constants and `y_flip`, and the sampler state records of
    /// `pipe`'s sampled images: the buffer, the offset of the record and that of the draw block (`draw_bytes` of it, 0: the
    /// pipeline has none, the push constants and draw parameters are in the record).
    fn state_slot(&mut self, pipe: &Pipeline, bp: usize, xf: ViewportXform, draw_bytes: u64) -> (BufferId, u64, u64) {
        let records = pipe.state_records.len() + pipe.pair_records.len();
        let bytes = state_buffer_bytes(records, pipe.push_banks) as usize;
        // (The bytes of the slot before the last are the buffer to fill: a draw makes one for every pass it is cut into.)
        let mut data = std::mem::take(&mut self.state_spare);
        data.clear();
        data.resize(bytes, 0);
        // (A pipeline with a draw block has its push constants and parameters there: the record's are zeros.)
        let split = draw_bytes > 0;
        if !split {
            data[..PUSH_CONSTANT_BYTES as usize].copy_from_slice(&self.push);
        }
        // (The push constant banks after the first follow the sampler state records.)
        for b in 1..=pipe.push_banks {
            if let Some(bank) = self.push_banks.get(b as usize - 1) {
                let at = vk_shader::push_bank_offset(records as u32, b) as usize;
                data[at..at + PUSH_CONSTANT_BYTES as usize].copy_from_slice(bank);
            }
        }
        let y_flip = Y_FLIP_OFFSET as usize;
        data[y_flip..y_flip + 4].copy_from_slice(&xf.y_flip.to_le_bytes());
        for (i, w) in xf.scale.iter().chain(&xf.bias).enumerate() {
            let at = vk_shader::VIEWPORT_XFORM_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in self.draw_params.iter().enumerate().filter(|_| !split) {
            let at = Y_FLIP_OFFSET as usize + 4 + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in self.target.iter().enumerate() {
            let at = vk_shader::TARGET_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        let at = vk_shader::LINE_WIDTH_OFFSET as usize;
        data[at..at + 4].copy_from_slice(&self.draw_line_width.to_le_bytes());
        let at = vk_shader::FRAGMENT_FLAGS_OFFSET as usize;
        data[at..at + 4].copy_from_slice(&self.draw_fragment_flags.to_le_bytes());
        for (i, w) in self.draw_dst.iter().enumerate() {
            let at = vk_shader::DST_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in self.draw_discard.iter().enumerate() {
            let at = vk_shader::DISCARD_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in self.draw_nv.iter().enumerate() {
            let at = vk_shader::NV_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in self.draw_fsr.iter().enumerate() {
            let at = vk_shader::FSR_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in self.draw_fdm.iter().enumerate() {
            let at = vk_shader::FDM_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in self.draw_conservative.iter().enumerate() {
            let at = vk_shader::CONSERVATIVE_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in self.draw_ms.iter().enumerate() {
            let at = vk_shader::MS_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        // Where the heaps a shader indexes itself start in the arena of the device address space.
        for (i, heap) in [&self.heap_resource, &self.heap_sampler].into_iter().enumerate() {
            if let Some(h) = heap {
                let at = vk_shader::HEAP_OFFSET as usize + 4 * i;
                data[at..at + 4].copy_from_slice(&(h.address.wrapping_sub(crate::bda::BDA_BASE) as u32).to_le_bytes());
            }
        }
        for (offset, words) in [(vk_shader::DISPATCH_BASE_OFFSET, self.dispatch_base), (vk_shader::DISPATCH_GROUPS_OFFSET, self.dispatch_groups)] {
            for (i, w) in words.iter().enumerate() {
                let at = offset as usize + 4 * i;
                data[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        let at = vk_shader::SAMPLE_POSITION_OFFSET as usize;
        data[at..at + 4].copy_from_slice(&self.draw_sample_position.0.to_le_bytes());
        data[at + 4..at + 8].copy_from_slice(&self.draw_sample_position.1.to_le_bytes());
        for (i, w) in self.draw_line_stipple.iter().enumerate() {
            let at = vk_shader::LINE_STIPPLE_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        for (i, w) in xf.size.iter().enumerate() {
            let at = vk_shader::VIEWPORT_SIZE_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        // The depth bias of the vertex stage: the value, the clamp, the mode (none, a constant, a step of the depth) and the scale.
        let bias = &self.draw_shader_bias;
        let mode = (if bias.value == 0.0 { 0u32 } else if bias.float_step { 2 } else { 1 })
            | if self.draw_neg_one { vk_shader::DEPTH_NEG_ONE } else { 0 }
            | if self.draw_soft_depth.is_some() { vk_shader::DEPTH_SOFT } else { 0 }
            | match (self.draw_depth_remap, self.draw_depth_mapped) {
                (_, true) => vk_shader::DEPTH_MAPPED,
                (Some(_), false) => vk_shader::DEPTH_REMAP,
                (None, false) => 0,
            };
        let at = vk_shader::DEPTH_BIAS_OFFSET as usize;
        data[at..at + 4].copy_from_slice(&bias.value.to_le_bytes());
        data[at + 4..at + 8].copy_from_slice(&self.draw_bias_clamp.to_le_bytes());
        data[at + 8..at + 12].copy_from_slice(&mode.to_le_bytes());
        data[at + 12..at + 16].copy_from_slice(&self.draw_depth_scale.to_le_bytes());
        let at = vk_shader::DEPTH_MIN_OFFSET as usize;
        data[at..at + 4].copy_from_slice(&self.draw_depth_remap.unwrap_or(0.0).to_le_bytes());
        for (i, w) in self.draw_soft_depth.unwrap_or([0.0; 8]).iter().enumerate() {
            let at = vk_shader::SOFT_OFFSET as usize + 4 * i;
            data[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
        let at = vk_shader::CLOCK_OFFSET as usize;
        // (The time of the submission differs from one draw to the next: only a pipeline that reads it has it in its record.)
        let clock = if pipe.reads_clock { shader_clock() } else { 0 };
        data[at..at + 8].copy_from_slice(&clock.to_le_bytes());
        let at = vk_shader::BIAS_SCALE_OFFSET as usize;
        data[at..at + 4].copy_from_slice(&self.draw_bias_scale.to_le_bytes());
        let at = vk_shader::DEPTH_STORE_OFFSET as usize;
        data[at..at + 4].copy_from_slice(&self.draw_depth_store.0.to_le_bytes());
        data[at + 4..at + 8].copy_from_slice(&self.draw_depth_store.1.to_le_bytes());
        // The records only read the descriptors of the bound sets (unless a record reads per-submission state): the
        // block of the last draw with the same sets, unchanged since, is reused.
        let span = STATE_BYTES as usize..STATE_BYTES as usize + records * SAMPLER_STATE_BYTES as usize;
        let key = self.record_key(pipe, bp);
        let cached = key.as_ref().is_some_and(|k| match lock(&self.dev.state_records).records.get(k) {
            Some(r) if r.len() == span.len() => {
                data[span.clone()].copy_from_slice(r);
                true
            }
            _ => false,
        });
        if !cached {
            self.fill_records(pipe, bp, &mut data[span.clone()]);
            if let Some(k) = key {
                lock(&self.dev.state_records).records.insert(k, data[span.clone()].to_vec());
            }
        }
        self.place_state(data, bytes, draw_bytes)
    }

    /// The sampler state records of `pipe` for the sets bound for `bp` (`records`: theirs, [`SAMPLER_STATE_BYTES`] each, in record
    /// order).
    fn fill_records(&self, pipe: &Pipeline, bp: usize, records: &mut [u8]) {
        for (i, &(set, binding, element)) in pipe.state_records.iter().enumerate() {
            let at = i * SAMPLER_STATE_BYTES as usize;
            let entry = pipe.groups.iter().flat_map(|g| g.entries.iter()).find(|e| e.set == set && e.binding == binding && e.element == element);
            let kind = entry.map(|e| e.kind);
            let pooled_tensor = kind == Some(EntryKind::Tensor) && entry.is_some_and(|e| e.pooled);
            let record = match kind {
                // (The record after the shape's of a pooled tensor, which has the key twice: the place of its bytes in the pool, if it has one.)
                Some(EntryKind::Tensor) if pooled_tensor && i > 0 && pipe.state_records[i - 1] == (set, binding, element) => {
                    sampler_state::tensor_pool_record(self.pool_bases.get(&(set, binding, element)).copied().unwrap_or(0))
                }
                // (One with no part of the pool has no elements.)
                Some(EntryKind::Tensor) if pooled_tensor && !self.pool_bases.contains_key(&(set, binding, element)) => crate::tensor::TensorView::null_record(),
                Some(EntryKind::BufferedStorageImage | EntryKind::BufferedTexelBuffer) if entry.is_some_and(|e| e.pooled) => self.pooled_record(bp, set, binding, element),
                Some(EntryKind::BufferedStorageImage | EntryKind::BufferedTexelBuffer) => self.mirror_record(bp, set, binding, element),
                // (A null texel buffer has no texels.)
                Some(EntryKind::UniformTexelBuffer | EntryKind::StorageTexelBuffer) => sampler_state::texel_buffer_record(self.bound_texel(bp, set, binding, element).as_deref()),
                Some(EntryKind::StorageImage) => {
                    let view = self.bound_image(bp, set, binding, element).and_then(|(v, _)| v);
                    sampler_state::storage_view_record(view.as_deref())
                }
                Some(EntryKind::Tensor) => match self.bound_tensor(bp, set, binding, element) {
                    Some(v) => v.record(),
                    // (A null tensor has no elements.)
                    None => crate::tensor::TensorView::null_record(),
                },
                Some(EntryKind::StorageBuffer) if entry.is_some_and(|e| e.windows > 0) => self.window_record(set, bp, binding, element, entry.map_or(0, |e| e.windows)),
                Some(EntryKind::UniformBuffer | EntryKind::StorageBuffer) => self.buffer_record(set, bp, binding, element),
                // (What has no binding of its own in a pipeline reading its buffers from the arena is a buffer in the arena, or an image read by hand.)
                None if pipe.arena_buffers && self.bound_image(bp, set, binding, element).is_none() && self.bound_texel(bp, set, binding, element).is_none() => self.arena_record(set, bp, binding, element),
                _ => self.sampler_record(pipe, bp, set, binding, element),
            };
            records[at..at + SAMPLER_STATE_BYTES as usize].copy_from_slice(&record);
        }
        for p in &pipe.pair_records {
            let at = p.state as usize * SAMPLER_STATE_BYTES as usize;
            let record = self.pair_record(bp, p);
            records[at..at + SAMPLER_STATE_BYTES as usize].copy_from_slice(&record);
        }
    }

    /// Which of `pipe`'s sampler state records for the sets bound for `bp` need no emulation in its lookups (see
    /// [`crate::pipeline::plain_records`]); 0 for a pipeline without lookups the hardware can make. The records are kept for the
    /// draw's state slot.
    fn plain_mask(&self, pipe: &Pipeline, bp: usize) -> u64 {
        if !pipe.plain_lookups {
            return 0;
        }
        let len = (pipe.state_records.len() + pipe.pair_records.len()) * SAMPLER_STATE_BYTES as usize;
        let key = self.record_key(pipe, bp);
        if let Some(k) = &key {
            if let Some(r) = lock(&self.dev.state_records).records.get(k).filter(|r| r.len() == len) {
                return crate::pipeline::plain_records(r);
            }
        }
        let mut records = vec![0u8; len];
        self.fill_records(pipe, bp, &mut records);
        let mask = crate::pipeline::plain_records(&records);
        if let Some(k) = key {
            lock(&self.dev.state_records).records.insert(k, records);
        }
        mask
    }

    /// Writes the state record `data` (`bytes` long) into the arena (unless it is the last one written) and returns where it is:
    /// the buffer, the record's offset, and that of the draw block of the draw (`draw_bytes` long: the push constants and draw
    /// parameters of now, written unless they are the last block's; 0: the pipeline has none). The record and the block are in one
    /// buffer, which the state group binds for both.
    fn place_state(&mut self, data: Vec<u8>, bytes: usize, draw_bytes: u64) -> (BufferId, u64, u64) {
        let serial = self.stream.submissions();
        let split = draw_bytes > 0;
        // (A record that is not the last one written may be one of the few before in this submission: a draw block's pipeline has
        // its push constants and parameters out of the record, which is the same for many draws of a few pipelines that take turns.)
        let mut hit = self.slot.as_ref().is_some_and(|s| s.serial == serial && s.data == data);
        if !hit && split {
            if let Some(i) = self.recent_records.iter().position(|r| r.serial == serial && r.data == data) {
                let found = self.recent_records.swap_remove(i);
                if let Some(old) = self.slot.replace(found) {
                    self.keep_recent(old);
                }
                hit = true;
                if times::on() {
                    times::note_state(times::RECENT_HITS, 0);
                }
            }
        } else if hit && times::on() {
            times::note_state(times::LAST_HITS, 0);
        }
        let (buffer, offset) = if hit {
            self.state_spare = data;
            let s = self.slot.as_ref().expect("hit");
            (s.buffer, s.offset)
        } else {
            let align = if split { self.dev.state_alignment() } else { STATE_SLOT as usize };
            let before = self.stream.arena_remaining();
            let at = match self.stream.arena_write(&data, align) {
                Some(off) => {
                    if times::on() {
                        let used = (before - self.stream.arena_remaining()) as u64;
                        times::ARENA_STATE.fetch_add(used, std::sync::atomic::Ordering::Relaxed);
                        times::note_state(times::RECORDS_WRITTEN, used);
                        times::note_changes(self.slot.as_ref().map(|s| &s.data[..]), &data);
                    }
                    (self.stream.arena_buffer(), off)
                }
                None => {
                    // Arena full: a buffer of its own, written now (it is never rewritten).
                    let size = if split { (bytes as u64).next_multiple_of(align as u64) + draw_bytes } else { bytes as u64 };
                    let b = self.stream.temp_buffer("vk state", size, buffer_usage::STORAGE | buffer_usage::COPY_DST);
                    self.dev.adapter.write_buffer(b, 0, &data);
                    (b, 0)
                }
            };
            if let Some(old) = self.slot.replace(Slot { buffer: at.0, offset: at.1, data, serial, origin: None, epoch: 0 }) {
                if split {
                    self.keep_recent(old);
                } else {
                    self.state_spare = old.data;
                }
            }
            at
        };
        if !split {
            return (buffer, offset, 0);
        }
        self.place_draw(buffer, offset, bytes, hit, draw_bytes)
    }

    /// Writes the draw block of the draw (`draw_bytes` long: the draw parameters, then the push constants of bank 0) next to its
    /// state record, which is at `offset` of `buffer` (`bytes` long; `hit`: it was written for an earlier draw), unless it is
    /// the last one written; returns the buffer, the record's offset and the block's (see [`Exec::place_state`]).
    fn place_draw(&mut self, buffer: BufferId, offset: u64, bytes: usize, hit: bool, draw_bytes: u64) -> (BufferId, u64, u64) {
        let serial = self.stream.submissions();
        let epoch = self.push_epoch;
        let params: [u8; 12] = bytemuck_params(self.draw_params);
        // (The push constants have not changed since the last block was made, and the parameters are its: it is this draw's.)
        if let Some(d) = self.draw_slot.as_ref().filter(|d| d.serial == serial && d.buffer == buffer && d.epoch == epoch && d.data.len() == draw_bytes as usize && d.data[..12] == params) {
            if times::on() {
                times::note_state(times::DRAW_HITS, 0);
            }
            return (buffer, offset, d.offset);
        }
        // The draw block: the draw parameters, then the push constants of bank 0.
        let mut block = std::mem::take(&mut self.draw_spare);
        block.clear();
        for w in self.draw_params {
            block.extend_from_slice(&w.to_le_bytes());
        }
        block.resize(vk_shader::DRAW_HEADER_BYTES as usize, 0);
        let pc = (draw_bytes as usize - vk_shader::DRAW_HEADER_BYTES as usize).min(PUSH_CONSTANT_BYTES as usize);
        block.extend_from_slice(&self.push[..pc]);
        block.resize(draw_bytes as usize, 0);
        if let Some(d) = self.draw_slot.as_mut().filter(|d| d.serial == serial && d.buffer == buffer && d.data == block) {
            let at = d.offset;
            d.epoch = epoch;
            self.draw_spare = block;
            if times::on() {
                times::note_state(times::DRAW_HITS, 0);
            }
            return (buffer, offset, at);
        }
        let align = self.dev.state_alignment();
        let arena = self.stream.arena_buffer();
        let before = self.stream.arena_remaining();
        let at = if buffer == arena { self.stream.arena_write(&block, align) } else { None };
        let at = match at {
            Some(off) => {
                if times::on() {
                    times::note_state(times::DRAWS_WRITTEN, (before - self.stream.arena_remaining()) as u64);
                }
                off
            }
            None if buffer != arena && offset == 0 && self.slot.as_ref().is_some_and(|s| s.buffer == buffer && s.serial == serial) && !hit => {
                // (The record just went to a buffer of its own, made with room for the block after it.)
                let off = (bytes as u64).next_multiple_of(align as u64);
                self.dev.adapter.write_buffer(buffer, off, &block);
                off
            }
            None => {
                // Arena full, or the record is in a buffer of its own already: both in a buffer of their own.
                let rec = self.slot.as_ref().map(|s| s.data.clone()).unwrap_or_default();
                let off = (rec.len() as u64).next_multiple_of(align as u64);
                let b = self.stream.temp_buffer("vk state", off + draw_bytes, buffer_usage::STORAGE | buffer_usage::COPY_DST);
                self.dev.adapter.write_buffer(b, 0, &rec);
                self.dev.adapter.write_buffer(b, off, &block);
                if let Some(old) = self.slot.replace(Slot { buffer: b, offset: 0, data: rec, serial, origin: None, epoch: 0 }) {
                    self.keep_recent(old);
                }
                if let Some(old) = self.draw_slot.replace(Slot { buffer: b, offset: off, data: block, serial, origin: None, epoch }) {
                    self.draw_spare = old.data;
                }
                return (b, 0, off);
            }
        };
        if let Some(old) = self.draw_slot.replace(Slot { buffer, offset: at, data: block, serial, origin: None, epoch }) {
            self.draw_spare = old.data;
        }
        (buffer, offset, at)
    }

    /// The draw of a template replay whose state record is the template's `rec` (a pipeline with a draw block and no push constant banks:
    /// the record is the template's as it is) when that was placed already in this submission (the last record, or a recent one): its
    /// draw block is placed next to it. `None`: the record is to be placed ([`Exec::note_origin`] after).
    pub(super) fn template_record_hit(&mut self, rec: &Arc<[u8]>, draw_bytes: u64) -> Option<(BufferId, u64, u64)> {
        let serial = self.stream.submissions();
        let same = |s: &Slot| s.serial == serial && s.origin.as_ref().is_some_and(|o| Arc::ptr_eq(o, rec));
        if !self.slot.as_ref().is_some_and(same) {
            let i = self.recent_records.iter().position(same)?;
            let found = self.recent_records.swap_remove(i);
            if let Some(old) = self.slot.replace(found) {
                self.keep_recent(old);
            }
            if times::on() {
                times::note_state(times::RECENT_HITS, 0);
            }
        } else if times::on() {
            times::note_state(times::LAST_HITS, 0);
        }
        let s = self.slot.as_ref()?;
        let (buffer, offset, bytes) = (s.buffer, s.offset, s.data.len());
        Some(self.place_draw(buffer, offset, bytes, true, draw_bytes))
    }

    /// The last state record placed is the template record `rec` (see [`Exec::template_record_hit`]).
    pub(super) fn note_origin(&mut self, rec: &Arc<[u8]>) {
        if let Some(s) = self.slot.as_mut() {
            if s.data[..] == rec[..] {
                s.origin = Some(rec.clone());
            }
        }
    }

    /// The draw that repeats the one before ([`Repeat`]) with a draw block and no push constant banks: its state record is the last
    /// one placed, as it is (only the push constants and the draw parameters changed, which are in the block).
    pub(super) fn repeat_record_hit(&mut self, draw_bytes: u64) -> Option<(BufferId, u64, u64)> {
        let serial = self.stream.submissions();
        let s = self.slot.as_ref().filter(|s| s.serial == serial)?;
        let (buffer, offset, bytes) = (s.buffer, s.offset, s.data.len());
        if times::on() {
            times::note_state(times::LAST_HITS, 0);
        }
        Some(self.place_draw(buffer, offset, bytes, true, draw_bytes))
    }

    /// Keeps the state record `old`, which is no longer the last one, among the recent ones of the submission (the oldest and
    /// those of earlier submissions go).
    fn keep_recent(&mut self, old: Slot) {
        let serial = self.stream.submissions();
        let arena = self.stream.arena_buffer();
        self.recent_records.retain(|r| r.serial == serial);
        if old.serial != serial || old.buffer != arena {
            self.state_spare = old.data;
            return;
        }
        if self.recent_records.len() >= RECENT_RECORDS {
            let gone = self.recent_records.remove(0);
            self.state_spare = gone.data;
        }
        self.recent_records.push(old);
    }

    /// The key of `pipe`'s state records in [`crate::device::StateRecordCache`] for the sets bound for `bp`; `None` when a
    /// record reads more than the descriptors (buffers, tensors, mirrors and pools of the submission, the address arena).
    fn record_key(&self, pipe: &Pipeline, bp: usize) -> Option<(u64, usize, Vec<(u64, u64)>)> {
        if pipe.state_records.is_empty() && pipe.pair_records.is_empty() {
            return None;
        }
        let pure = {
            let mut c = lock(&self.dev.state_records);
            *c.pure.entry(pipe.id).or_insert_with(|| {
                pipe.state_records.iter().all(|&(set, binding, element)| {
                    let entry = pipe.groups.iter().flat_map(|g| g.entries.iter()).find(|e| e.set == set && e.binding == binding && e.element == element);
                    match entry.map(|e| e.kind) {
                        Some(
                            EntryKind::Tensor
                            | EntryKind::BufferedStorageImage
                            | EntryKind::BufferedTexelBuffer
                            | EntryKind::UniformBuffer
                            | EntryKind::StorageBuffer,
                        ) => false,
                        None => !pipe.arena_buffers,
                        _ => true,
                    }
                })
            })
        };
        if !pure {
            return None;
        }
        let mut numbers: Vec<u32> = pipe.state_records.iter().map(|r| r.0).chain(pipe.pair_records.iter().flat_map(|p| [p.texture.0, p.sampler.0])).collect();
        numbers.sort_unstable();
        numbers.dedup();
        let sets = numbers
            .iter()
            .map(|&n| self.sets[bp].get(n as usize).and_then(|b| b.as_ref()).map_or((0, 0), |b| (b.set.id, lock(&b.set.data).version)))
            .collect();
        Some((pipe.id, bp, sets))
    }

    /// Binds the groups of `pipe` to the open pass from the descriptor sets bound for `bp` (0: graphics, 1: compute).
    /// `render`: a render pass (else compute). `None`: a descriptor set the pipeline needs is not bound or incomplete.
    /// Whether the bind group of `g` depends on nothing but its member sets (no copies of buffers or images stand in for their
    /// descriptors, no arena, no records of the fragments, no staged inline blocks, no residency records), so that it can be kept
    /// in [`Exec::group_memo`].
    fn group_memo_able(&self, g: &GroupSpec, members: &[u32], bp: usize) -> bool {
        !g.with_arena
            && !g.with_ms
            && !(g.with_state && !self.dst_views.is_empty())
            && !g.entries.iter().any(|e| matches!(e.kind, EntryKind::InputAttachment | EntryKind::Bindless) || e.residency.is_some())
            && !self.snapshots.keys().any(|k| members.contains(&k.0))
            && !self.view_snapshots.keys().any(|k| members.contains(&k.0))
            && members.iter().all(|&n| {
                self.sets[bp].get(n as usize).and_then(|b| b.as_ref()).is_some_and(|b| !b.set.layout.bindings.iter().any(|x| x.ty == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK))
            })
    }

    /// The group and dynamic offsets [`Exec::group_memo`] holds for `g`, when its member sets bound for `bp` are the ones it was made for.
    fn group_memo_hit(&self, g: &GroupSpec, members: &[u32], bp: usize, state: BufferId) -> Option<(gpu::BindGroupId, Vec<u32>)> {
        let m = self.group_memo.get(&(bp, g.group))?;
        if m.spec != g as *const GroupSpec as usize || m.layout_id != g.layout_id || m.state != state || m.sets.len() != members.len() {
            return None;
        }
        for (&n, kept) in members.iter().zip(&m.sets) {
            let b = self.sets[bp].get(n as usize).and_then(|b| b.as_ref())?;
            if Arc::as_ptr(&b.set) as usize != kept.0 || b.set.id != kept.1 || b.dynamic != kept.3 || lock(&b.set.data).version != kept.2 {
                return None;
            }
        }
        Some((m.group, m.offsets.clone()))
    }

    fn bind_groups(&mut self, pipe: &Arc<Pipeline>, groups: &[GroupSpec], bp: usize, render: bool, xf: ViewportXform) -> Option<()> {
        let draw_bytes = groups.iter().find(|g| g.with_state).map_or(0, |g| g.draw_bytes);
        let (state_buf, state_off, draw_off) = self.state_slot(pipe, bp, xf, draw_bytes);
        self.last_state = (state_buf, state_off);
        for g in groups {
            // The descriptor sets the group is made of (a pipeline with more sets than the device has groups shares groups).
            let members = g.sets();
            let memo_able = !g.is_empty() && self.group_memo_able(g, &members, bp);
            let hit = if memo_able { self.group_memo_hit(g, &members, bp, state_buf) } else { None };
            let (group, mut offsets) = if let Some(hit) = hit {
                hit
            } else if g.is_empty() {
                (self.dev.empty_group(), Vec::new())
            } else {
                let mut sets: Vec<(u32, &Arc<DescriptorSet>)> = Vec::new();
                for &number in &members {
                    match self.sets[bp].get(number as usize).and_then(|b| b.as_ref()) {
                        Some(b) => sets.push((number, &b.set)),
                        None => {
                            diag(&format!("descriptor set {number} is not bound"));
                            return None;
                        }
                    }
                }
                let mut replaced: gpu::FxHashMap<(u32, u32, u32), (BufferId, u64)> = self.snapshots.iter().filter(|((s, _, _), _)| members.contains(s)).map(|(k, v)| (*k, *v)).collect();
                self.replace_bindless(pipe, &mut replaced);
                let mut views: gpu::FxHashMap<(u32, u32, u32), gpu::TextureViewId> =
                    self.view_snapshots.iter().filter(|((s, _, _), _)| members.contains(s)).map(|(k, v)| (*k, *v)).collect();
                // The copies of the attachments the fragment shader reads the destination in belong to the state group.
                if g.with_state {
                    views.extend(self.dst_views.iter().map(|(k, v)| (*k, *v)));
                }
                // An input attachment of an array view (multiview) is read at the layer being rendered.
                let (layer, sample) = self.rp.as_ref().map_or((0, 0), |a| (a.layer, a.sample));
                for e in g.entries.iter().filter(|e| e.kind == EntryKind::InputAttachment) {
                    if views.contains_key(&(e.set, e.binding, e.element)) {
                        continue;
                    }
                    if let Some((Some(v), _)) = self.bound_image(bp, e.set, e.binding, e.element) {
                        let v = self.single_of(&v).unwrap_or(v);
                        // (One that picks its sample reads all the samples of the layer, another the layer of the sample being drawn.)
                        if e.sample_array && v.image.samples > 1 {
                            if let Some(id) = v.samples(layer.min(v.layer_count.saturating_sub(1)), None) {
                                views.insert((e.set, e.binding, e.element), id);
                            }
                        } else if v.image.samples > 1 {
                            if let Some(id) = v.input_sample(layer, sample) {
                                views.insert((e.set, e.binding, e.element), id);
                            }
                        } else if v.is_layered() {
                            if let Some(id) = v.input_layer(layer) {
                                views.insert((e.set, e.binding, e.element), id);
                            }
                        }
                    }
                }
                let id = bind_group(self.dev, self.stream, g, &sets, state_buf, &replaced, &views, &mut self.scoped_groups)?;
                let bound = |number: u32| self.sets[bp].get(number as usize).and_then(|b| b.as_ref()).map(|b| (&*b.set.layout, &b.dynamic[..]));
                let mut offsets = dynamic_offsets(g, bound);
                // A copy holds the range from its start: the dynamic offset does not apply.
                for (n, e) in g.entries.iter().filter(|e| e.dynamic).enumerate() {
                    if replaced.contains_key(&(e.set, e.binding, e.element)) {
                        offsets[n] = 0;
                    }
                }
                if memo_able {
                    let sets = members
                        .iter()
                        .filter_map(|&n| self.sets[bp].get(n as usize).and_then(|b| b.as_ref()))
                        .map(|b| (Arc::as_ptr(&b.set) as usize, b.set.id, lock(&b.set.data).version, b.dynamic.clone()))
                        .collect();
                    let memo = GroupMemo { spec: g as *const GroupSpec as usize, layout_id: g.layout_id, state: state_buf, sets, group: id, offsets: offsets.clone() };
                    self.group_memo.insert((bp, g.group), memo);
                }
                (id, offsets)
            };
            if g.with_state {
                // (The draw block's binding comes before the record's.)
                if g.draw_bytes > 0 {
                    offsets.push(draw_off as u32);
                }
                offsets.push(state_off as u32);
            }
            if render {
                let i = g.group as usize;
                if self.applied.groups.len() <= i {
                    self.applied.groups.resize(i + 1, None);
                }
                let want = Some((group, offsets.clone()));
                if self.applied.groups[i] == want {
                    continue;
                }
                self.applied.groups[i] = want;
            }
            self.stream.pass_command(Command::SetBindGroup { index: g.group, group, dynamic_offsets: offsets });
            // Storage buffers the shader may write (the range the descriptor binds: the rest of the buffer is as it was).
            for e in g.entries.iter().filter(|e| matches!(e.kind, EntryKind::StorageBuffer | EntryKind::Tensor if e.writable) || e.kind == EntryKind::BufferedTexelBuffer) {
                let Some(b) = self.sets[bp].get(e.set as usize).and_then(|b| b.as_ref()) else { continue };
                let data = lock(&b.set.data);
                let Some((bi, _)) = b.set.layout.find(e.binding) else { continue };
                match data.slots[bi].get(e.element as usize) {
                    // (A windowed one may write all its windows hold, which is more than one binding: see `crate::windows`.)
                    Some(crate::descriptor::Descriptor::Buffer { buffer, offset, range }) if e.kind == EntryKind::StorageBuffer && e.windows > 0 => {
                        let avail = buffer.gpu_size().saturating_sub(*offset) & !3;
                        let want = if *range == VK_WHOLE_SIZE { avail } else { range.next_multiple_of(4).min(avail) };
                        buffer.mark_range_written(*offset, self.dev.windows.cover(*offset, want, e.windows).1);
                    }
                    Some(crate::descriptor::Descriptor::Buffer { buffer, offset, range }) if e.kind == EntryKind::StorageBuffer => {
                        let start = offset + b.dynamic_offset(e.binding, e.element);
                        buffer.mark_range_written(start, crate::descriptor::bound_size(self.dev, buffer, start, *range, false, e.min_size));
                    }
                    Some(crate::descriptor::Descriptor::Tensor(v)) if e.kind == EntryKind::Tensor => v.tensor.buffer().mark_gpu_written(),
                    Some(crate::descriptor::Descriptor::TexelBuffer(v)) if e.kind == EntryKind::BufferedTexelBuffer => v.buffer.mark_gpu_written(),
                    _ => {}
                }
            }
        }
        Some(())
    }

    /// Whether the bound graphics pipeline's vertex stage reads its draw index.
    fn gfx_uses_draw_id(&self) -> bool {
        self.gfx.as_ref().is_some_and(|p| matches!(&p.kind, Kind::Graphics(g) if g.uses_draw_id))
    }

    /// Whether the bound graphics pipeline draws patches.
    fn gfx_is_tessellated(&self) -> bool {
        self.gfx.as_ref().is_some_and(|p| matches!(&p.kind, Kind::Graphics(g) if g.tess.is_some()))
    }

    /// The most instances of a draw of `count` vertices (or indices) with the bound tessellated pipeline whose patches the passes of
    /// one draw hold: the records between the passes are one buffer binding each (`Exec::tess_passes`), so a draw of more instances is
    /// made as draws of that many (the primitive IDs start again at each instance, as they would). None: not tessellated, or no limit.
    fn tess_instance_room(&self, count: u32) -> Option<u32> {
        let Kind::Graphics(g) = &self.gfx.as_ref()?.kind else { return None };
        let t = g.tess.as_ref()?;
        let patch_points = if t.dynamic_patch_points { self.patch_points } else { t.patch_points };
        if patch_points == 0 || count < patch_points {
            return None;
        }
        let l = t.layout;
        let patches = u64::from(count / patch_points);
        let per_instance = (u64::from(count) * u64::from(l.cache_stride) * 4)
            .max(patches * u64::from(l.cp_count) * u64::from(l.cp_stride) * 4)
            .max(patches * u64::from(l.patch_stride) * 4);
        let limits = self.dev.adapter.limits();
        let limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        (per_instance > 0).then(|| (limit / per_instance).min(u64::from(u32::MAX)) as u32)
    }

    /// Prepares and runs a draw: `emit(self, fan)` issues the draw command(s) after the state is applied.
    fn draw(&mut self, indexed: bool, emit: impl Fn(&mut Self, bool)) {
        // (Vertices and indices in a buffer of several WebGPU buffers are read from a stand-in of one, whatever the draw does with them.)
        let bound = self.segmented_vertices();
        self.draw_prepared(indexed, emit);
        if let Some((vbufs, index)) = bound {
            (self.vbufs, self.index) = (vbufs, index);
        }
        self.restart_list = None;
        self.flush_image_mirrors();
        self.flush_bda();
    }

    /// The views a draw runs its passes for, one after the other: the stages ahead of the rasterizer (tessellation and
    /// geometry shaders, and a vertex shader that stores, run as passes, once per draw) read the view index, so every view of the
    /// subpass needs its own run (the passes of a subpass of one view read that one, not the one of the draw before).
    fn per_view_runs(&self) -> Option<Vec<u32>> {
        let views = self.subpass_views().filter(|v| !v.is_empty())?;
        let p = self.gfx.as_ref()?;
        matches!(&p.kind, Kind::Graphics(g) if g.uses_view_index && (g.tess.is_some() || g.geom.is_some() || g.mesh.is_some() || g.vs_capture)).then_some(views)
    }

    fn draw_prepared(&mut self, indexed: bool, emit: impl Fn(&mut Self, bool)) {
        let Some(views) = self.per_view_runs() else {
            self.draw_once(indexed, emit);
            return self.flush_writebacks();
        };
        let (range, tess_args, draw_id, mesh_batch) = (self.vrange, self.tess_args, self.draw_id, self.mesh_batch);
        for view in views {
            (self.vrange, self.tess_args, self.draw_id, self.mesh_batch) = (range, tess_args, draw_id, mesh_batch);
            self.view_only = Some(view);
            self.target[0] = view as i32;
            self.draw_once(indexed, &emit);
            self.flush_writebacks();
        }
        self.view_only = None;
    }

    fn draw_once(&mut self, indexed: bool, emit: impl Fn(&mut Self, bool)) {
        self.pull_memo.set(None);
        self.in_draw = true;
        self.draw_once_stages(indexed, emit);
        self.in_draw = false;
        self.pull_memo.set(None);
    }

    fn draw_once_stages(&mut self, indexed: bool, emit: impl Fn(&mut Self, bool)) {
        let mut laps = times::Laps::start();
        let range = self.vrange.take();
        let mut tess_args = self.tess_args.take();
        // BaseVertex is the first vertex of a draw without indices and the vertex offset of an indexed one.
        let draw_id = std::mem::take(&mut self.draw_id);
        self.draw_params = match tess_args {
            Some(a) => [if a.indexed { a.vertex_offset as u32 } else { a.first_vertex }, a.first_instance, draw_id],
            None => [0, 0, draw_id],
        };
        let Some(pipe) = self.gfx.clone() else {
            diag("draw without a pipeline");
            return;
        };
        // (The sets of descriptor buffers are what the variants below are chosen by: an offset of a storage block among them too.)
        if self.desc_sets[0].iter().any(Option::is_some) {
            self.resolve_descriptor_buffers(0);
        }
        let pipe = self.with_heap_arrays(pipe);
        let pipe = self.with_storage_formats(pipe, 0);
        let pipe = self.with_sparse_checks(pipe, 0);
        let pipe = self.with_alias_safety(pipe, 0);
        let pipe = self.with_arena_windows(pipe, 0);
        self.prove_vertex_range(&pipe, tess_args);
        // Primitive restart that WebGPU's strips do not give: the draw is the list of the primitives. (Worked out ahead of the
        // draws that replay another one, which are not made with this one's indices: a draw before it, such as an empty draw of an
        // indirect list, may have had none of the indices that restart this one. A rewritten draw is made in full.)
        self.restart_list = None;
        if let (true, Some(list)) = (indexed, self.forced_list) {
            // (A piece of a draw cut into runs of the primitives of its list.)
            self.restart_list = Some(list);
        } else if let (true, Some(a), Kind::Graphics(g)) = (indexed, tess_args, &pipe.kind) {
            self.restart_list = self.restart_rewrite(g, &a);
        }
        laps.lap(0);
        self.exact_draw_begins();
        if self.draw_repeat(&pipe, indexed, &emit) {
            template::count(template::REPEATS);
            return;
        }
        if self.draw_from_template(&pipe, indexed, tess_args, &emit) {
            return;
        }
        template::count(template::FULL);
        let Kind::Graphics(g) = &pipe.kind else { return };
        // The first vertex, the first instance and the draw index are in the state buffer, so a draw that differs in them from the
        // one before binds another record of it: only the stages that read them (a vertex shader's built-ins, the passes ahead of
        // the draw and the pulled vertex stage, below) have them there, the draws of the others bind the same group again.
        let raw_params = self.draw_params;
        let params_read = g.reads_base || g.uses_draw_id || g.geom.is_some() || g.tess.is_some() || g.mesh.is_some() || g.vs_capture || g.xfb.is_some() || self.xfb_counting();
        if !params_read {
            self.draw_params = [0; 3];
        }
        let discard = if g.dynamic.rasterizer_discard_enable { self.dynamic.discard.unwrap_or(g.rasterizer_discard) } else { g.rasterizer_discard };
        // (Only a geometry shader emits to other streams than the first: a draw that rasterizes one of them has nothing to draw.)
        let stream = if g.dynamic.raster_stream { self.dynamic.raster_stream.unwrap_or(g.raster_stream) } else { g.raster_stream };
        let discard = discard || (g.geom.is_none() && stream != 0);
        // The stages before the rasterizer still run when it discards the primitives (their stores are visible).
        let side_effects = g.geom.is_some() || g.tess.is_some() || g.mesh.is_some() || g.vs_capture || self.xfb_counting();
        if (discard && !side_effects) || self.rp.is_none() {
            return;
        }
        // (The list has no indices of the application's: it is drawn from its own, and a list that makes no primitive draws nothing.)
        if let (Some(r), Some(a)) = (self.restart_list, tess_args) {
            if r.count == 0 {
                return;
            }
            tess_args = Some(TessArgs { count: r.count, first_index: 0, ..a });
        }
        // (The list has a topology of its own: a pull plan made before this point is of the strip.)
        self.pull_memo.set(None);
        if let Some(a) = tess_args {
            self.count_input(g, &a);
        }
        // (The passes that run ahead of the draw read no destinations: the copies of the draw before are gone.)
        self.draw_dst = [0; vk_shader::DST_WORDS as usize];
        self.draw_early = [0; 3];
        self.dst_views.clear();
        self.tile_views.clear();
        self.draw_line_width = self.effective_line_width(g);
        self.draw_fragment_flags = self.effective_fragment_flags(g);
        self.draw_discard = self.effective_discard(g);
        self.draw_fsr = self.effective_fsr(g);
        self.draw_fdm = [0, 0, 0, self.fragment_invocations(g)];
        self.draw_line_stipple = self.line_stipple_words(g);
        self.draw_conservative = self.conservative_words(g);
        laps.lap(1);
        self.resolve_descriptor_buffers(0);
        self.resolve_heap(&pipe.layout, 0);
        self.sync_texel_buffers(&pipe, 0);
        laps.lap(2);
        let submissions = self.stream.submissions();
        self.plan_buffer_scope(&pipe, 0);
        laps.lap(3);
        self.plan_image_feedback(&pipe, 0);
        self.plan_scaled_ints(&pipe, 0);
        self.plan_depth_decodes(&pipe, 0);
        laps.lap(4);
        self.sync_peers(&pipe, 0);
        self.mirror_storage_images(&pipe, 0);
        self.sync_segment_ranges(&pipe, 0);
        self.sync_part_views(&pipe, 0);
        self.sync_bda(&pipe, 0);
        self.plan_bindless(&pipe, 0);
        laps.lap(5);
        let vl = self.effective_vertex_layout(&pipe, g);
        let decoded = self.decode_vertices(&vl, g, range);
        self.gather_merged_vertices(g);
        laps.lap(6);
        // A vertex shader that stores runs ahead of the draw as a compute pass (ending the render pass, resumed below).
        let capture_run = if g.vs_capture && g.tess.is_none() {
            match tess_args {
                Some(a) => match self.capture_pass(&pipe, g, &a) {
                    Some(r) => Some(r),
                    None => return,
                },
                None => {
                    diag("a capture draw without its parameters");
                    return;
                }
            }
        } else {
            None
        };
        // A mesh shader's passes (and the task shader's) run ahead of the draw: the draw reads the vertices they made.
        let capture_run = match &g.mesh {
            Some(me) => match self.mesh_batch.take() {
                Some(batch) => match self.mesh_passes(&pipe, g, me, batch) {
                    Some((run, args)) => {
                        tess_args = Some(args);
                        Some(run)
                    }
                    None => return,
                },
                None => {
                    diag("a mesh draw without its launch");
                    return;
                }
            },
            None => capture_run,
        };
        // A geometry shader's passes run ahead of the draw too: the draw reads the vertices they emitted.
        let mut capture_run = match (&g.geom, tess_args) {
            (Some(ge), Some(a)) => {
                let run = match (&g.tess, &ge.feed) {
                    (Some(t), Some(feed)) => self.tess_geometry_passes(&pipe, g, t, ge, feed, &a),
                    _ => self.geometry_passes(&pipe, g, ge, &a),
                };
                match run {
                    Some(r) => Some(r),
                    None => return,
                }
            }
            (Some(_), None) => {
                diag("a geometry draw without its parameters");
                return;
            }
            _ => capture_run,
        };
        // A tessellated draw first runs its compute passes (ending the render pass, which is resumed below).
        let tess_run = match (&g.tess, tess_args) {
            // (A geometry shader after the tessellation ran its passes above.)
            (Some(_), Some(_)) if g.geom.is_some() => None,
            // Stores, polygon mode, larger points and wider lines: the evaluation shader runs as a pass of its own and a
            // pulled vertex stage draws the vertices it wrote.
            (Some(t), Some(a)) if self.pull_plan(g).is_some() => match self.tess_records_passes(&pipe, g, t, &a) {
                Some(r) => {
                    capture_run = Some(r);
                    None
                }
                None => return,
            },
            (Some(t), Some(a)) => match self.tess_passes(&pipe, g, t, &a, false) {
                Some(r) => Some(r),
                None => return,
            },
            (Some(_), None) => {
                diag("a tessellated draw without its parameters");
                return;
            }
            _ => None,
        };
        // Transform feedback and the queries that count primitives (a tessellated or geometry draw's are counted by its passes).
        if g.geom.is_none() && g.tess.is_none() && g.mesh.is_none() && self.xfb_counting() {
            if let Some(a) = tess_args {
                if !self.xfb_plain(&pipe, g, &a) {
                    return;
                }
            }
        }
        self.retake_view_copies(&pipe, submissions);
        if !self.stream.render_pass_open() && !self.resume_pass() {
            return;
        }
        if discard {
            return;
        }
        laps.lap(7);

        // Pipeline variant.
        let index_format = self.index.as_ref().map(|(_, _, t)| *t).or(self.null_index).and_then(to_index_format);
        let mut key = VariantKey::default_for(g);
        key.fit = self.pass_fit(g);
        key.round_depth = g.round_depth && self.depth_holds_rounded();
        // (Into natively multisampled stand-ins the draw is made once, with the sample mask in the pipeline: see `crate::native_ms`.)
        key.native_ms = self.native_key(g);
        let native = key.native_ms != 0;
        let d = &mut key.dynamic;
        let mut cull_both = g.static_cull_both;
        if g.dynamic.cull_mode {
            if let Some(c) = self.dynamic.cull {
                cull_both = c == VK_CULL_MODE_FRONT_AND_BACK;
                d.cull = Some(crate::pipeline::cull_mode_of(c));
            }
        }
        if g.dynamic.front_face {
            d.front_ccw = self.dynamic.front_ccw;
        }
        if self.dynamic.indirect_front_ccw.is_some() {
            d.front_ccw = self.dynamic.indirect_front_ccw;
        }
        if self.flip_winding {
            d.front_ccw = Some(!d.front_ccw.unwrap_or(g.base.primitive.front_ccw));
        }
        if let (Some(t), None) = (&g.tess, &g.geom) {
            // The tessellator generates OpenGL's winding; the upper left origin reverses it, which comes to the same as
            // reversing which faces are the front ones.
            let upper_left = if t.dynamic_domain_origin { self.domain_upper_left } else { t.upper_left };
            if upper_left {
                d.front_ccw = Some(!d.front_ccw.unwrap_or(g.base.primitive.front_ccw));
            }
        }
        if g.dynamic.primitive_topology {
            d.topology = self.dynamic.topology.and_then(crate::pipeline::dynamic_topology);
            // (A fan is drawn as the list of its triangles.)
            if self.draw_is_fan(g) {
                d.topology = Some(gpu::PrimitiveTopology::TriangleList);
            }
        }
        if let Some(r) = &self.restart_list {
            d.topology = crate::pipeline::dynamic_topology(r.topology);
        }
        if cull_both {
            // Culling both faces draws no triangle (points and lines are not culled).
            let topology = d.topology.unwrap_or(g.base.primitive.topology);
            if self.draw_is_fan(g) || matches!(topology, gpu::PrimitiveTopology::TriangleList | gpu::PrimitiveTopology::TriangleStrip) {
                return;
            }
        }
        if g.dynamic.depth_test_enable {
            d.depth_test = self.dynamic.depth_test;
        }
        if g.dynamic.depth_write_enable {
            d.depth_write = self.dynamic.depth_write;
        }
        if g.dynamic.depth_compare_op {
            d.depth_compare = self.dynamic.depth_compare.map(crate::pipeline::compare_op);
        }
        if g.dynamic.stencil_test_enable {
            d.stencil_test = self.dynamic.stencil_test;
        }
        if g.dynamic.stencil_op {
            d.stencil_ops = Some([0, 1].map(|i| self.dynamic.stencil_ops[i].unwrap_or(g.static_stencil_ops[i])));
        }
        if g.dynamic.targets() {
            d.targets = Some(self.effective_targets(g));
        }
        if g.dynamic.depth_clamp_enable || g.dynamic.depth_clip_enable {
            // WebGPU's unclipped depth is a clamp: depth is clipped unless clamped, or unless clipping is turned off.
            let clamp = if g.dynamic.depth_clamp_enable { self.dynamic.depth_clamp.unwrap_or(g.static_clamp) } else { g.static_clamp };
            let clip = if g.dynamic.depth_clip_enable { self.dynamic.depth_clip } else { g.static_clip }.unwrap_or(!clamp);
            d.unclipped = Some(!clip && self.dev.physical.has(gpu::Feature::DepthClipControl));
        }
        // Polygon mode LINE and POINT: the vertex stage draws the triangles' edges or corners itself, and culls.
        let mut pulled_run: Option<PulledRun> = None;
        let mut pulled_spec: template::PulledSpec = None;
        let mut pulled_past = false;
        // The draw makes lines or points of the triangles (a polygon mode).
        let mut edges_draw = false;
        if tess_run.is_none() {
            let reads_past = self.vertices_past_buffers(&vl, range);
            pulled_past = reads_past;
            if let Some(plan) = if reads_past { self.pull_plan_for(g, true) } else { self.pull_plan(g) } {
                self.draw_params = raw_params;
                let Some(a) = tess_args else {
                    diag("a pulled draw without its parameters");
                    return;
                };
                let cull = key.dynamic.cull.unwrap_or(g.base.primitive.cull_mode);
                let front_ccw = key.dynamic.front_ccw.unwrap_or(g.base.primitive.front_ccw);
                // The vertex stage tests the facing on the positions it wrote, before the Y flip of a viewport with a
                // positive height.
                let flipped = self.viewport_at(g, 0).is_none_or(|v| v.height >= 0.0);
                let ccw = front_ccw != flipped;
                // Triangles drawn as they are keep the pipeline's culling; edges and corners are culled by the vertex stage.
                let edges = plan.polygon != vk_shader::PullPolygon::Fill;
                edges_draw = edges;
                // (The quads of large points and wide lines are not culled: culling only applies to polygons.)
                let quads = plan.large_points || plan.wide_lines;
                let face = match cull {
                    _ if !edges => None,
                    gpu::CullMode::Back => Some(vk_shader::PulledFace { front: true, back: false, ccw }),
                    gpu::CullMode::Front => Some(vk_shader::PulledFace { front: false, back: true, ccw }),
                    gpu::CullMode::None => None,
                };
                let Some(run) = self.pulled_run(g, &a, plan, face, capture_run.as_ref()) else { return };
                pulled_spec = Some((plan, face, run.module.id));
                key.pulled = run.module.id;
                key.dynamic.topology = Some(match run.module.cfg.topology() {
                    vk_shader::PulledTopology::Triangles => gpu::PrimitiveTopology::TriangleList,
                    vk_shader::PulledTopology::Lines => gpu::PrimitiveTopology::LineList,
                    vk_shader::PulledTopology::Points => gpu::PrimitiveTopology::PointList,
                });
                if edges || quads {
                    key.dynamic.cull = Some(gpu::CullMode::None);
                }
                pulled_run = Some(run);
            }
        }
        let d = &mut key.dynamic;
        if g.dynamic.vertex_input && self.dynamic.vertex_input.is_some() {
            d.vertex = Some(crate::pipeline::VertexKey(vl.clone()));
        }
        let mut repack = [0u32; 8];
        for (slot, &r) in vl.repack.iter().enumerate().take(8) {
            repack[slot] = r;
        }
        if g.dynamic.vertex_stride {
            let mut strides = [0u32; 8];
            for (slot, &vb) in vl.bindings.iter().enumerate().take(8) {
                let stride = self.vstrides.get(vb as usize).copied().unwrap_or(0);
                strides[slot] = stride;
                if vl.convert.get(slot).is_some_and(|c| c.is_some()) {
                    // The decoded copy has the layout's stride (none when every vertex reads the same data).
                    strides[slot] = if stride == 0 { 0 } else { vl.buffers[slot].array_stride as u32 };
                    continue;
                }
                if stride % 4 != 0 {
                    repack[slot] = stride;
                    strides[slot] = stride.next_multiple_of(4);
                }
            }
            d.strides = Some(strides);
        }
        laps.lap(8);
        if pulled_run.is_some() {
            // The pulled vertex stage takes no vertex buffers.
            key.dynamic.vertex = None;
            key.dynamic.strides = None;
        }
        let topology = key.dynamic.topology.unwrap_or(g.base.primitive.topology);
        let strip = matches!(topology, gpu::PrimitiveTopology::LineStrip | gpu::PrimitiveTopology::TriangleStrip);
        let mask = self.unfilterable_mask(&pipe, 0);
        let binding_variant = (mask != 0).then(|| pipe.binding_variant(mask));
        let (groups, layout) = match binding_variant.as_ref() {
            Some(v) => (&v.groups[..], &v.layout),
            None => (&pipe.groups[..], &g.layout),
        };
        let pulled_layout;
        let layout = match (&tess_run, &pulled_run) {
            (Some(r), _) => &r.variant.eval_layout,
            (None, Some(r)) => {
                pulled_layout = r.module.layout(self.dev, mask, r.extra_group, groups);
                &pulled_layout
            }
            _ => layout,
        };
        key.unfilt = mask;
        key.plain = self.plain_mask(&pipe, 0);
        laps.lap(9);
        if strip && indexed {
            key.strip_index = index_format;
        }
        self.draw_neg_one = if g.dynamic.depth_clip_neg_one { self.dynamic.clip_neg_one.unwrap_or(g.static_neg_one) } else { g.static_neg_one };
        self.draw_shader_bias = g.static_bias_shader;
        self.draw_bias_clamp = g.static_bias.2;
        self.draw_bias_count = g.static_bias.0;
        if g.dynamic.depth_bias || g.dynamic.depth_bias_enable {
            let on = if g.dynamic.depth_bias_enable { self.dynamic.bias_enable.unwrap_or(g.static_bias_enable) } else { g.static_bias_enable };
            self.draw_shader_bias = Default::default();
            let (c, s, clamp) = if !on {
                (0.0, 0.0, 0.0)
            } else if g.dynamic.depth_bias {
                let depth = self.rp.as_ref().and_then(|a| a.rp.depth_format(a.subpass));
                match crate::formats::bias_plan_of(depth, self.bias_representation, self.bias.0) {
                    Ok(shader) => {
                        self.draw_shader_bias = shader;
                        (0.0, self.bias.1, self.bias.2)
                    }
                    Err(count) => (count, self.bias.1, self.bias.2),
                }
            } else {
                self.draw_shader_bias = g.static_bias_shader;
                g.static_bias
            };
            self.draw_bias_clamp = clamp;
            self.draw_bias_count = c;
            key.bias = (c.round() as i32, s.to_bits(), clamp.to_bits());
        }
        let soft_slope = if g.dynamic.depth_bias || g.dynamic.depth_bias_enable { f32::from_bits(key.bias.1) } else { g.static_bias.1 };
        // WebGPU's bias is for triangles: the lines and points a polygon mode makes of them have the constant bias added by the vertex
        // stage, as exactly as the format allows.
        if edges_draw {
            let on = if g.dynamic.depth_bias_enable { self.dynamic.bias_enable.unwrap_or(g.static_bias_enable) } else { g.static_bias_enable };
            let (constant, repr) = if g.dynamic.depth_bias { (self.bias.0, self.bias_representation) } else { (g.static_bias_constant, g.static_bias_repr) };
            let representation = repr.map_or(VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT, |r| r.representation);
            let depth = self.rp.as_ref().and_then(|a| a.rp.depth_format(a.subpass));
            if let (true, Ok(shader)) = (on, crate::formats::bias_plan_of(depth, Some(crate::formats::BiasRepr { representation, exact: true }), constant)) {
                self.draw_shader_bias = shader;
            }
        } else if matches!(topology, gpu::PrimitiveTopology::LineList | gpu::PrimitiveTopology::LineStrip | gpu::PrimitiveTopology::PointList) {
            // Only polygons are biased: the lines and points of these topologies take none from the vertex stage either.
            self.draw_shader_bias = Default::default();
        }
        // The early depth and stencil tests of a fragment shader that has effects they decide: its module makes them against the
        // copies of the attachments as this primitive finds them (the draw is cut into primitives), and discards what they stop.
        // With `EarlyFragmentTests` the draws that update depth and stencil (the pipeline's tests and writes, an empty fragment
        // stage) come first and the shader's draws have the tests off.
        // (The copies are of the attachments as the draw found them: the test is exact for a draw of one primitive, which a pipeline
        // with early tests is cut to. Other draws, an indirect one for example, keep the order WebGPU has.)
        let one_primitive = tess_args.is_some_and(|a| a.instances <= 1 && matches!(self.serial_cut(indexed), Some(Cut::Primitives { per, .. }) if a.count <= per));
        // (The tests of post-depth coverage are made for the primitives of a draw not cut to one too: the copies are the draw's.)
        let early = if one_primitive || g.post_depth { self.early_words(g, &key) } else { None };
        self.draw_early = early.unwrap_or([0; 3]);
        let early_first = early.is_some() && g.early.as_ref().is_some_and(|e| e.update_first);
        // The samples the early tests pass are counted by their own draws, ahead of the shader's discards and sample mask (alpha to coverage
        // takes the alpha the shader outputs: its draw counts).
        let count_early = early_first && !g.static_alpha_to_coverage && !g.dynamic.alpha_to_coverage;
        let tests_off = early_first.then(|| {
            let mut k = key.clone();
            k.dynamic.depth_test = Some(false);
            k.dynamic.stencil_test = Some(false);
            k.stencil_masks.1 = 0;
            k.cull = 0;
            k
        });
        let passes = self.stencil_passes(g, key);
        // The draws of the target (variant, stencil reference, whether it only updates depth and stencil).
        let mut specs: Vec<(VariantKey, u32, bool)> = Vec::with_capacity(passes.len() + 1);
        match tests_off {
            Some(tests_off) => {
                specs.extend(passes.into_iter().map(|(mut k, r)| {
                    k.ds_only = true;
                    (k, r, true)
                }));
                specs.push((tests_off, 0, false));
            }
            None => specs.extend(passes.into_iter().map(|(k, r)| (k, r, false))),
        }
        // The draws the blend constant splits the draw into (one unless the targets read it in different ways).
        let single_pass = [ConstPass { alpha_constant: false, targets: None }];
        let split_passes;
        let const_passes: &[ConstPass] = if g.uses_const_alpha {
            split_passes = split_constants(&self.effective_blends(g));
            &split_passes
        } else {
            &single_pass
        };
        let blend = if g.dynamic.blend_constants { self.blend } else { g.static_blend_constants };

        // A geometry shader that writes the layer or the viewport index sends each primitive to one of them: the draw is
        // repeated for every layer and viewport, each time keeping the primitives that went there.
        let (routes_layer, routes_viewport) = (g.routes_layer, g.routes_viewport);
        let layers: Vec<u32> = match self.subpass_views() {
            Some(_) if self.view_only.is_some() => self.view_only.into_iter().collect(),
            Some(views) => views,
            None if routes_layer => (0..self.rp.as_ref().map_or(1, |a| a.fb.layers).max(1)).collect(),
            None => vec![0],
        };
        let viewport_count = if routes_viewport { (if g.dynamic.viewport { self.viewport_count } else { g.static_viewports.len() }).max(1) as u32 } else { 1 };
        // With `VK_QCOM_multiview_per_view_viewports`, a view that the pre-rasterization stages give no viewport index uses the viewport
        // and the scissor numbered like the view.
        let per_view_viewports = !routes_viewport && self.subpass_views().is_some() && self.dev.enabled.has_feature("multiviewPerViewViewports");
        // A multisampled image is drawn one sample at a time (to the layer of the sample, the geometry moved so that the layer's
        // pixel centers are where the samples are), the samples the sample mask leaves out not at all.
        let samples = self.draw_samples(g);
        let mask = if native { !0 } else { self.effective_sample_mask(g) };
        // A fragment shader that exports the stencil reference sets the stencil by the value of its own fragments: the draw is made
        // in steps, one per bit and value of the stencil (each keeps the fragments whose reference has that value there, and may
        // change that bit only).
        let steps = self.stencil_export_steps(g);
        // A subpass of more color attachments than a pass has targets is drawn once for each group of them. The group with the
        // lowest attachments is the last: it is the one that changes depth and stencil (and counts the queries), so that the
        // others, which only test, find them as the draw found them.
        let target_groups = self.subpass_groups();
        let owner = target_groups[0];
        let targets: Vec<(u32, u32, u32, Option<(u32, u32)>, u32)> = layers
            .iter()
            .flat_map(|&l| {
                let viewports = if per_view_viewports { l..l + 1 } else { 0..viewport_count };
                viewports.flat_map(move |v| (0..samples).map(move |s| (l, v, s)))
            })
            .filter(|&(_, _, s)| mask >> s & 1 != 0)
            .flat_map(|(l, v, s)| steps.iter().map(move |&step| (l, v, s, step)))
            .flat_map(|(l, v, s, step)| target_groups.iter().rev().map(move |&group| (l, v, s, step, group)))
            .collect();
        laps.lap(10);
        let (remap, clamp_range, clamp) = {
            let clamp = if g.dynamic.depth_clamp_enable { self.dynamic.depth_clamp.unwrap_or(g.static_clamp) } else { g.static_clamp };
            let clip = if g.dynamic.depth_clip_enable { self.dynamic.depth_clip } else { g.static_clip }.unwrap_or(!clamp);
            // (`VK_EXT_depth_clamp_control`: a clamped depth goes to the range the draw names instead of the viewport's.)
            let range = if g.dynamic.depth_clamp_range { self.dynamic.clamp_range.unwrap_or(g.static_clamp_range) } else { g.static_clamp_range };
            let range = range.filter(|_| clamp);
            ((!clamp && !clip) || range.is_some(), range, clamp)
        };
        // A float depth attachment that is to hold depths beyond 0 to 1 (`VK_EXT_depth_range_unrestricted`, see [`crate::depthrange`])
        // stores them in a range that holds the depths of the viewports (and the range a clamped depth goes to) from here on.
        let depth_image = self.depth_image();
        let rangeable = depth_image.clone().filter(|i| crate::depthrange::can_range(i) && !self.fed_back.contains(&i.id));
        if let Some(img) = rangeable.as_ref() {
            let used: Vec<usize> = if per_view_viewports { layers.iter().map(|&l| l as usize).collect() } else { (0..viewport_count as usize).collect() };
            let mut spans: Vec<(f32, f32)> = used.into_iter().filter_map(|i| self.viewport_at(g, i)).map(|v| (v.minDepth, v.maxDepth)).collect();
            spans.extend(clamp_range);
            let low = spans.iter().map(|s| s.0.min(s.1)).fold(f32::INFINITY, f32::min);
            let high = spans.iter().map(|s| s.0.max(s.1)).fold(f32::NEG_INFINITY, f32::max);
            // A constant bias moves the depths of the draw beyond the viewport's (to the side of its sign): the image holds that too.
            // (A depth that is clamped, to the viewport's range or the one the draw names, ends there: the bias does not move it beyond.)
            let (low, high) = if spans.is_empty() || clamp || !self.dev.enabled.has_extension("VK_EXT_depth_range_unrestricted") {
                (low, high)
            } else {
                let shader = self.draw_shader_bias;
                let (count, step) = if shader.value != 0.0 { (shader.value, shader.float_step) } else { (self.draw_bias_count, true) };
                let reach = crate::depthrange::bias_reach(count, step, self.draw_bias_clamp, low.abs().max(high.abs()));
                if count < 0.0 { (low - reach, high) } else { (low, high + reach) }
            };
            if !spans.is_empty() && (crate::depthrange::outside(low) || crate::depthrange::outside(high)) {
                self.cover_depth(img, low, high);
            }
        }
        // A fragment shader that exports the depth may export one beyond 0 to 1: the image holds what a copy of unknown data may bring in.
        if g.exports_depth && self.dev.enabled.has_extension("VK_EXT_depth_range_unrestricted") {
            if let Some(img) = rangeable.as_ref() {
                self.cover_depth(img, 0.0, crate::depthrange::UNKNOWN_REACH);
            }
        }
        let stored_range = depth_image.as_ref().and_then(|i| i.range());
        if let Some(r) = stored_range.filter(|_| self.draw_bias_clamp != 0.0) {
            Self::range_bias_clamp(g, &mut specs, self.draw_bias_clamp, r.width());
        }
        self.draw_depth_store = stored_range.map_or((0.0, 1.0), |r| (r.lo(), 1.0 / r.width()));
        let fragment_flags = self.draw_fragment_flags | if stored_range.is_some() { vk_shader::FRAGMENT_DEPTH_RANGED } else { 0 };
        // The fragment shader of a pipeline with effects on memory makes them once for each fragment: the records of the pixels (a
        // slot for each primitive in them) tell the invocation of the first sample a primitive covers in a pixel from the others.
        // Each layer and viewport has an epoch of its own (a fragment is one of a layer and a viewport); the passes over its samples,
        // the steps of a stencil export and the groups of color targets all shade the same fragments.
        let ms_slots = if pulled_run.is_some() && self.ms_active(g) {
            let (tw, th) = self.target_size();
            self.dev.ms_plan(u64::from(tw) * u64::from(th)).map(|(slots, bytes)| {
                self.dev.prepare_ms_cache(&mut self.stream, bytes);
                slots
            })
        } else {
            None
        };
        if g.ms_once && self.draw_samples(g) > 1 {
            diag(&match ms_slots {
                Some(slots) => format!("a multisampled draw makes the effects of its fragments once ({slots} records for each pixel)"),
                None => format!("a multisampled draw shades every sample (pulled vertex stage: {}, records fit: {})", pulled_run.is_some(), self.dev.ms_plan(1).is_some()),
            });
        }
        // The mask of the samples a triangle covers in a pixel (the fragment shader reads it): the samples of the draw, its sample mask and
        // the positions of the samples, for the fragment stage to test them against the triangle.
        let mut mask_words = [0u32; vk_shader::MS_WORDS as usize - 4];
        if let (Some(n), true) = (self.mask_in_samples(g), pulled_run.as_ref().is_some_and(|r| r.module.cfg.conservative)) {
            mask_words[0] = n + 1;
            mask_words[1] = mask as u32;
            mask_words[2] = (mask >> 32) as u32;
            for t in 0..n {
                let (x, y) = self.sample_position(g, n, t);
                let packed = ((x * 128.0).round().clamp(0.0, 127.0) as u32) << 8 | (y * 128.0).round().clamp(0.0, 127.0) as u32;
                mask_words[4 + (t / 2) as usize] |= packed << (16 * (t % 2));
            }
        }
        let mut ms_epochs: HashMap<(u32, u32), u32> = HashMap::new();
        let mut tiled = None;
        // A draw that makes nothing but what it draws to the targets of the samples makes one pass for each, instead of one for each
        // switch from a target to another (a pass costs the GPU far more than the few draws of one sample).
        laps.lap(11);
        // (What `Repeat` asks of the draw: see the end of this function.)
        let targets_len = targets.len();
        let repeatable = targets_len == 1 && !self.draw_is_fan(g);
        let mut vertex_direct = true;
        let mut repeat_xf: Option<ViewportXform> = None;
        let lanes = target_groups.len() == 1
            && steps.iter().all(Option::is_none)
            && pulled_run.is_none()
            && tess_run.is_none()
            && ms_slots.is_none()
            && self.draw_in_lanes(&pipe, g, samples);
        // A draw whose every target is a plain draw of one variant may become a template (see `template`): what each target's pass
        // bound is recorded after its draw.
        let mut capture = template::enabled()
            && !self.draw_is_fan(g)
            && specs.len() == 1
            && const_passes.len() == 1
            && (pulled_run.is_none() || (tess_args.is_some() && !pulled_past && self.merged_vertices.is_none()))
            && tess_run.is_none()
            && capture_run.is_none()
            && self.restart_list.is_none()
            && early.is_none()
            && ms_slots.is_none()
            && self.view_only.is_none()
            && steps.iter().all(Option::is_none)
            && !self.xfb_counting()
            && !self.statistics_queries_active()
            && self.exact_occ.is_none()
            && self.snapshots.is_empty()
            && self.view_snapshots.is_empty()
            && self.templatable_now(&pipe, indexed);
        let mut recs: Vec<template::TargetRec> = Vec::new();
        let mut cap_variant: Option<gpu::RenderPipelineRef> = None;
        for (layer, viewport_index, sample, step, group) in targets {
            // (A pipeline that renders to fewer attachments than the subpass has nothing to draw in the groups past its own.)
            if group != owner && g.base.targets.len() <= group as usize * g.target_width {
                continue;
            }
            if tiled != Some((layer, viewport_index)) {
                tiled = Some((layer, viewport_index));
                self.snapshot_tiles(&pipe, layer);
            }
            // The steps of a stencil export shade the same fragments into the same attachments: the first (which keeps the fragments
            // after their effects) makes the records the others find. WebGPU orders the writes to storage buffers between passes, not
            // between the draws of one.
            if ms_slots.is_some() && step.is_some() && step == steps.get(1).copied().flatten() {
                self.serial_break(false);
            }
            self.snapshot_ms_inputs(layer, sample);
            self.snapshot_dst(&pipe, g, layer, sample, group);
            self.bind_rate_attachment(&pipe, layer);
            self.bind_density_map(&pipe, g, layer);
            self.stream.set_lanes(lanes);
            self.set_target(layer, sample, group);
            // What the draw counts exactly in this pass (see `crate::exact_count`).
            let count_key = if self.exact_occ.is_some() || self.counting_invocations() { self.draw_count(g, group == owner) } else { None };
            self.target = [layer as i32, viewport_index as i32];
            let position = self.sample_position(g, samples, sample);
            self.draw_fragment_flags = fragment_flags | (sample & 255) << vk_shader::FRAGMENT_SAMPLE_INDEX_SHIFT;
            self.draw_nv = self.effective_viewport_nv(g, viewport_index as usize);
            self.draw_discard[0] &= !vk_shader::DISCARD_EXCLUSIVE_SCISSOR;
            if let Some(words) = self.effective_exclusive_scissor(g, viewport_index as usize) {
                self.draw_discard[0] |= vk_shader::DISCARD_EXCLUSIVE_SCISSOR;
                self.draw_discard[vk_shader::EXCLUSIVE_SCISSOR_WORD as usize..][..4].copy_from_slice(&words);
            }
            if let Some((bit, value)) = step {
                if bit == stencil_export::WHOLE {
                    self.draw_fragment_flags |= vk_shader::FRAGMENT_STENCIL_EXACT;
                    self.draw_dst[vk_shader::DST_STENCIL_STEP_WORD as usize] = value;
                } else {
                    self.draw_fragment_flags |= vk_shader::FRAGMENT_STENCIL_STEP | bit << vk_shader::FRAGMENT_STENCIL_BIT_SHIFT | value * vk_shader::FRAGMENT_STENCIL_VALUE;
                }
            }
            self.draw_sample_position = position;
            self.draw_ms = [0; vk_shader::MS_WORDS as usize];
            if let Some(slots) = ms_slots {
                let epoch = *ms_epochs.entry((layer, viewport_index)).or_insert_with(|| self.dev.ms_epoch());
                let width = self.target_size().0;
                self.draw_ms[..4].copy_from_slice(&[epoch, width, slots - 1, 0]);
            }
            self.draw_ms[4..].copy_from_slice(&mask_words);
            laps.lap(12);
            // Viewport and scissor.
            let (tw, th) = self.target_size();
            let vp = self.viewport_at(g, viewport_index as usize)
                .unwrap_or(VkViewport { x: 0.0, y: 0.0, width: tw as f32, height: th as f32, minDepth: 0.0, maxDepth: 1.0 });
            let (wx, wy, ww, wh, y_flip) = if vp.height >= 0.0 {
                (vp.x, vp.y, vp.width, vp.height, -1.0f32)
            } else {
                (vp.x, vp.y + vp.height, vp.width, -vp.height, 1.0f32)
            };
            // WebGPU keeps the viewport inside the attachment: the part inside is the viewport, and the vertex shader maps
            // the clip space of the Vulkan viewport onto it.
            let (cx, cy) = (wx.max(0.0), wy.max(0.0));
            let (cw, ch) = (((wx + ww).min(tw as f32) - cx).max(0.0), ((wy + wh).min(th as f32) - cy).max(0.0));
            if cw <= 0.0 || ch <= 0.0 {
                capture = false;
                continue;
            }
            let xf = ViewportXform::new(y_flip, [wx, wy, ww, wh], [cx, cy, cw, ch], (0.5 - position.0, 0.5 - position.1));
            // (The vertices of a conservatively rasterized triangle are measured from the center of the Vulkan viewport.)
            self.draw_conservative[4] = wx + ww * 0.5;
            self.draw_conservative[5] = wy + wh * 0.5;
            // (The bias is in the depth of the viewport, the vertex stage adds to the clip space depth.)
            let depth_range = vp.maxDepth - vp.minDepth;
            // Depth that is neither clipped nor clamped goes to the range of the viewport without being limited to it (and to 0
            // to 1, by `depthClampZeroOne`): WebGPU's unclipped depth is limited to the viewport's, so it is given 0 to 1 and the
            // vertex stage does the mapping.
            // A depth range beyond 0 to 1 that the attachment cannot hold (it is not a float depth, or the range is the one the
            // hardware limits): the vertex stage maps the clip depth into the viewport's range, and the hardware limits it to
            // 0 to 1 when it clamps (a depth that is clipped instead is limited by the vertex stage).
            let fixed = stored_range.is_none() && (crate::depthrange::outside(vp.minDepth) || crate::depthrange::outside(vp.maxDepth));
            // WebGPU's viewport has its first depth below its last: an inverted one is given in order, with the clip depth turned
            // around (`w - z`) when it is clipped, which keeps the volume it is clipped by.
            let inverted = depth_range < 0.0;
            // (The depth the hardware holds of the depth `d`, in the range of a ranged attachment.)
            let stored = |d: f32| stored_range.map_or(d, |r| r.store(d).clamp(0.0, 1.0));
            self.draw_depth_mapped = false;
            let (min_depth, max_depth) = if remap || (fixed || inverted) && clamp {
                // (WebGPU limits depth to 0 to 1; the vertex stage maps the depth of the viewport into the range it clamps to. A ranged
                // image stores the depth in its range: the range it clamps to is mapped likewise.)
                let (limit_low, limit_high) = stored_range.map_or((0.0, 1.0), |r| (r.lo(), r.hi()));
                let across = (vp.minDepth.min(vp.maxDepth), vp.minDepth.max(vp.maxDepth));
                let (low, high) = clamp_range.unwrap_or(if clamp { across } else { (limit_low, limit_high) });
                let (low, high) = (low.clamp(limit_low, limit_high), high.clamp(limit_low, limit_high));
                let span = high - low;
                let k = if span > 0.0 { 1.0 / span } else { 0.0 };
                self.draw_depth_remap = Some((vp.minDepth - low) * k);
                self.draw_depth_scale = depth_range * k;
                self.draw_bias_scale = k;
                (stored(low), stored(high))
            } else if inverted && !fixed {
                self.draw_depth_remap = Some(1.0);
                self.draw_depth_scale = -1.0;
                self.draw_bias_scale = -1.0 / depth_range;
                (stored(vp.maxDepth), stored(vp.minDepth))
            } else if fixed {
                // (The depth is clipped, not clamped: the hardware clips by the depth the shader wrote and limits the fragment's to 0 to 1,
                // as the attachment does, and the fragment stage maps what the rasterizer interpolated into the range of the viewport,
                // which is the depth of each fragment: a mapping by the vertex stage would be interpolated in the range already limited.)
                let (first, size, to_z) = crate::depthrange::fragment_map(vp.minDepth, vp.maxDepth);
                self.draw_depth_remap = Some(first);
                self.draw_depth_scale = size;
                self.draw_bias_scale = to_z;
                self.draw_depth_mapped = true;
                (0.0, 1.0)
            } else {
                self.draw_depth_remap = None;
                self.draw_depth_scale = if depth_range != 0.0 { 1.0 / depth_range } else { 0.0 };
                (stored(vp.minDepth), stored(vp.maxDepth))
            };
            // A depth the fragment shader exports is the depth of the fragment: only a clamp takes it to the viewport's range (WebGPU always
            // limits an exported depth to the range of its viewport, so the viewport is given the whole range).
            let (min_depth, max_depth) = if g.exports_depth && !clamp { (0.0, 1.0) } else { (min_depth, max_depth) };
            // Depth the hardware cannot leave unclipped: the vertex stage keeps it inside the volume, and maps it into the viewport's range for
            // the fragment stage, which biases and clamps it (see `vk_shader::DEPTH_SOFT`).
            self.draw_soft_depth = None;
            let unclipped = g.soft_depth && !if g.dynamic.depth_clip_enable { self.dynamic.depth_clip } else { g.static_clip }.unwrap_or(!clamp);
            let (min_depth, max_depth) = if unclipped {
                let (low, high) = clamp_range.unwrap_or(if clamp { (vp.minDepth.min(vp.maxDepth), vp.minDepth.max(vp.maxDepth)) } else { (0.0, 1.0) });
                // (An attachment that holds a range past 0 to 1 is not limited to 0 to 1: see `depthrange`.)
                let (low, high) = if stored_range.is_some() { (low, high) } else { (low.clamp(0.0, 1.0), high.clamp(0.0, 1.0)) };
                self.draw_depth_mapped = false;
                self.draw_depth_remap = Some(vp.minDepth);
                self.draw_depth_scale = depth_range;
                // (The bias of the hardware moves a depth the fragment stage replaces: it is made there, with the slope of the depth it writes.)
                let slope = soft_slope;
                let (constant, step) = if self.draw_shader_bias.value != 0.0 {
                    (self.draw_shader_bias.value, self.draw_shader_bias.float_step)
                } else {
                    match depth_image.as_ref().map(|i| i.info.vk) {
                        Some(VK_FORMAT_D16_UNORM | VK_FORMAT_D16_UNORM_S8_UINT) => (self.draw_bias_count / 65535.0, false),
                        Some(VK_FORMAT_X8_D24_UNORM_PACK32 | VK_FORMAT_D24_UNORM_S8_UINT) => (self.draw_bias_count / 16777215.0, false),
                        _ => (self.draw_bias_count, true),
                    }
                };
                self.draw_shader_bias = Default::default();
                self.draw_soft_depth = Some([low, high, 0.0, 0.0, slope, constant, self.draw_bias_clamp, f32::from(u8::from(step))]);
                (0.0, 1.0)
            } else {
                (min_depth, max_depth)
            };
            let view = [cx, cy, cw, ch, min_depth, max_depth];
            if self.applied.viewport != Some(view) {
                self.stream.pass_command(Command::SetViewport { x: cx, y: cy, width: cw, height: ch, min_depth, max_depth });
                self.applied.viewport = Some(view);
            }
            let sc = self.scissor_at(g, viewport_index as usize)
                .unwrap_or(VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: tw, height: th } });
            let sx = sc.offset.x.max(0) as u32;
            let sy = sc.offset.y.max(0) as u32;
            let sw = sc.extent.width.min(tw.saturating_sub(sx));
            let sh = sc.extent.height.min(th.saturating_sub(sy));
            if sw == 0 || sh == 0 {
                capture = false;
                continue;
            }
            if self.applied.scissor != Some([sx, sy, sw, sh]) {
                self.stream.pass_command(Command::SetScissorRect { x: sx, y: sy, width: sw, height: sh });
                self.applied.scissor = Some([sx, sy, sw, sh]);
            }

            laps.lap(13);
            // Descriptors.
            self.commit_scope();
            if self.bind_groups(&pipe, groups, 0, true, xf).is_none() {
                capture = false;
                continue;
            }
            laps.lap(14);

            // Vertex buffers (a pulled vertex stage reads them as storage buffers).
            let vertex_bindings: &[u32] = if pulled_run.is_some() { &[] } else { &vl.bindings };
            for (slot, &vb) in vertex_bindings.iter().enumerate() {
                if vb == crate::pipeline::DEFAULT_VERTEX_BINDING {
                    // The inputs no attribute describes read the default values.
                    vertex_direct = false;
                    let (values, at) = self.stage_data(&crate::pipeline::default_vertex_values(), gpu::buffer_usage::VERTEX);
                    self.stream.pass_command(Command::SetVertexBuffer { slot: slot as u32, buffer: values, offset: at, size: None });
                    if self.applied.vbufs.len() <= slot {
                        self.applied.vbufs.resize(slot + 1, None);
                    }
                    self.applied.vbufs[slot] = None;
                    continue;
                }
                let Some(Some((buf, off))) = self.vbufs.get(vb as usize) else {
                    // A null vertex buffer (nullDescriptor, or the address 0 of a generated command) reads zeros as far as the draw reaches
                    // (an indirect draw, whose count is not known here, gets a megabyte).
                    let layout = &vl.buffers[slot];
                    let stride = layout.array_stride.max(self.vstrides.get(vb as usize).map_or(0, |&s| u64::from(s))).max(vl.reach[slot]);
                    let needed = match range {
                        Some([first_vertex, vertices, first_instance, instances]) => {
                            stride * u64::from(if layout.step_instance { first_instance + instances } else { first_vertex + vertices })
                        }
                        None => 1 << 20,
                    };
                    vertex_direct = false;
                    let zeros = self.stream.temp_buffer("vk null vertex buffer", needed.max(256), gpu::buffer_usage::VERTEX);
                    self.stream.pass_command(Command::SetVertexBuffer { slot: slot as u32, buffer: zeros, offset: 0, size: None });
                    if self.applied.vbufs.len() <= slot {
                        self.applied.vbufs.resize(slot + 1, None);
                    }
                    self.applied.vbufs[slot] = None;
                    continue;
                };
                if vl.convert.get(slot).is_some_and(|c| c.is_some()) {
                    vertex_direct = false;
                    let Some(Some(dec)) = decoded.get(slot) else {
                        diag("the vertex attributes of an emulated format could not be decoded");
                        continue;
                    };
                    self.stream.pass_command(Command::SetVertexBuffer { slot: slot as u32, buffer: *dec, offset: 0, size: None });
                    if self.applied.vbufs.len() <= slot {
                        self.applied.vbufs.resize(slot + 1, None);
                    }
                    self.applied.vbufs[slot] = None;
                    continue;
                }
                let Some(gpu) = buf.gpu() else { continue };
                let off = *off + vl.shifts.get(slot).copied().unwrap_or(0);
                if repack.get(slot).copied().unwrap_or(0) != 0 {
                    vertex_direct = false;
                    let (stride, instance) = (repack[slot], vl.buffers[slot].step_instance);
                    let buf = buf.clone();
                    let Some((staged, at)) = self.repacked_vertices(&buf, off, stride, vl.reach[slot], instance, range) else {
                        diag("a vertex stride that is not a multiple of 4 needs host-written vertex data");
                        continue;
                    };
                    self.stream.pass_command(Command::SetVertexBuffer { slot: slot as u32, buffer: staged, offset: at, size: None });
                    if self.applied.vbufs.len() <= slot {
                        self.applied.vbufs.resize(slot + 1, None);
                    }
                    self.applied.vbufs[slot] = None;
                    continue;
                }
                if self.applied.vbufs.len() <= slot {
                    self.applied.vbufs.resize(slot + 1, None);
                }
                if self.applied.vbufs[slot] != Some((gpu, off)) {
                    self.stream.pass_command(Command::SetVertexBuffer { slot: slot as u32, buffer: gpu, offset: off, size: None });
                    self.applied.vbufs[slot] = Some((gpu, off));
                }
            }
            // Index buffer.
            if indexed && !self.draw_is_fan(g) && tess_run.is_none() && pulled_run.is_none() && self.restart_list.is_none() {
                if let (Some((buf, off, _)), Some(fmt)) = (self.index.clone(), index_format) {
                    if let Some((bounded, at)) = self.bounded_indices(tess_args) {
                        vertex_direct = false;
                        self.stream.pass_command(Command::SetIndexBuffer { buffer: bounded, format: fmt, offset: at, size: None });
                        self.applied.index = None;
                    } else if let Some(gpu) = buf.gpu() {
                        if self.applied.index != Some((gpu, fmt, off)) {
                            self.stream.pass_command(Command::SetIndexBuffer { buffer: gpu, format: fmt, offset: off, size: None });
                            self.applied.index = Some((gpu, fmt, off));
                        }
                    }
                } else if let (None, Some(fmt)) = (&self.index, index_format) {
                    // A null index buffer supplies zero for every index: the draw reads a buffer of zeros as long as it
                    // reaches (an indirect draw, whose count is not known here, gets a megabyte).
                    let each: u64 = if fmt == IndexFormat::Uint16 { 2 } else { 4 };
                    let needed = match tess_args {
                        Some(a) if a.indexed => (u64::from(a.first_index) + u64::from(a.count)) * each,
                        _ => 1 << 20,
                    };
                    vertex_direct = false;
                    let zeros = self.stream.temp_buffer("vk null index buffer", needed, gpu::buffer_usage::INDEX);
                    self.stream.pass_command(Command::SetIndexBuffer { buffer: zeros, format: fmt, offset: 0, size: None });
                    self.applied.index = None;
                } else {
                    diag("indexed draw without an index buffer");
                    capture = false;
                    continue;
                }
            }
            laps.lap(15);
            let fan = self.draw_is_fan(g);
            if let Some(run) = &pulled_run {
                self.stream.pass_command(Command::SetBindGroup { index: run.extra_group, group: run.group, dynamic_offsets: Vec::new() });
                // The group takes the place of whatever a pipeline with more sets had there.
                if let Some(slot) = self.applied.groups.get_mut(run.extra_group as usize) {
                    *slot = None;
                }
            }
            if let (Some(run), Some(t)) = (&tess_run, &g.tess) {
                self.stream.pass_command(Command::SetBindGroup { index: t.extra_group, group: run.group, dynamic_offsets: Vec::new() });
                if let Some(slot) = self.applied.groups.get_mut(t.extra_group as usize) {
                    *slot = None;
                }
            }
            // (Only the group that owns depth and stencil updates them: the others test against what the draw found.)
            let ds_draws = if group == owner { specs.iter().filter(|s| s.2).count() } else { 0 };
            let mut ds_done = 0;
            for (spec_key, spec_ref, ds_only) in specs.iter().filter(|s| !s.2 || group == owner).map(|s| (&s.0, s.1, s.2)) {
                let mut sref = spec_ref;
                if ds_only && ds_done == 0 && count_early {
                    if !self.stream.occlusion_open() {
                        self.restart_span();
                    }
                } else if (ds_only && ds_done == 0 || !ds_only && count_early) && self.stream.occlusion_open() {
                    // (The samples these draws pass are counted by the shader's draw, after the effects of its tests; or the shader's draw
                    // counts none, the early tests' did.)
                    self.stream.pass_command(Command::EndOcclusionQuery);
                }
                if let Some((bit, value)) = step {
                    if bit == stencil_export::WHOLE {
                        // (The fragments of the step all have this reference where it matters: the pipeline tests and updates with it.)
                        sref = value & 0xFF;
                    } else {
                        // (The step changes its bit by the reference 0xFF or 0, through the write mask: see below.)
                        sref = if value == 1 { 0xFF } else { 0 };
                    }
                }
                let plain = [ConstPass { alpha_constant: false, targets: None }];
                let const_passes: &[ConstPass] = if ds_only { &plain } else { &const_passes };
                for (n, cp) in const_passes.iter().enumerate() {
                    let mut key = spec_key.clone();
                    if let Some((bit, _)) = step.filter(|&(bit, _)| bit != stencil_export::WHOLE) {
                        key.stencil_masks.1 &= 1 << bit;
                        // Only the last bit's steps write the color and the depth: the others test against what the draw found.
                        if bit != 7 {
                            key.dynamic.depth_write = Some(false);
                        }
                    }
                    if let Some(t) = &cp.targets {
                        key.dynamic.targets = Some(t.clone());
                    }
                    if step.is_some_and(|(bit, _)| bit < 7) {
                        let mut targets: Vec<Option<gpu::ColorTargetState>> = key.dynamic.targets.as_ref().map_or_else(|| g.base.targets.clone(), |t| t.to_vec());
                        targets.iter_mut().flatten().for_each(|t| t.write_mask = 0);
                        key.dynamic.targets = Some(targets.into());
                    }
                    if n + 1 != const_passes.len() || group != owner {
                        // Only the last draw changes depth and stencil: the earlier ones test against the same values.
                        key.dynamic.depth_write = Some(false);
                        key.stencil_masks.1 = 0;
                    }
                    key.group = group as u8;
                    key.depth_map = self.draw_depth_mapped;
                    key.count = Self::sub_draw_count(count_key, ds_only, count_early);
                    let variant = match &pulled_run {
                        Some(run) => g.variant_with(self.dev, &key, layout, &run.module.module),
                        None => g.variant(self.dev, &key, layout),
                    };
                    if capture {
                        cap_variant = Some(variant.clone());
                    }
                    if self.applied.pipeline != Some(variant.id()) {
                        self.stream.pass_command(Command::SetRenderPipeline(variant.id()));
                        self.applied.pipeline = Some(variant.id());
                    }
                    if self.applied.stencil_ref != Some(sref) {
                        self.stream.pass_command(Command::SetStencilReference(sref));
                        self.applied.stencil_ref = Some(sref);
                    }
                    let constant = if cp.alpha_constant { [blend[3]; 4] } else { blend };
                    if self.applied.blend != Some(constant) {
                        self.stream.pass_command(Command::SetBlendConstant(constant.map(|x| x as f64)));
                        self.applied.blend = Some(constant);
                    }
                    match (&tess_run, &pulled_run) {
                        // The evaluation shader draws every patch's vertices: the control pass counted them.
                        (Some(run), _) => self.stream.pass_command(Command::DrawIndirect { buffer: run.args, offset: 0 }),
                        (None, Some(run)) => {
                            self.stream.pass_command(Command::Draw {
                                vertex_count: run.vertex_count,
                                instance_count: run.instances,
                                first_vertex: 0,
                                first_instance: run.first_instance,
                            });
                        }
                        (None, None) => match (self.restart_list, tess_args) {
                            (Some(r), Some(a)) => self.restart_draw(&r, a.instances, a.vertex_offset, a.first_instance),
                            _ => emit(self, fan),
                        },
                    }
                }
                repeat_xf = Some(xf);
                if ds_only {
                    ds_done += 1;
                    if ds_done == ds_draws {
                        if count_early {
                            if self.stream.occlusion_open() {
                                self.stream.pass_command(Command::EndOcclusionQuery);
                            }
                        } else {
                            self.restart_span();
                        }
                    }
                }
            }
            if capture {
                match cap_variant.take().and_then(|v| self.target_rec(groups, &v, xf)) {
                    Some(r) => recs.push(r),
                    None => {
                        template::reason("template: target record");
                        capture = false;
                    }
                }
            }
        }
        self.stream.set_lanes(false);
        if count_early && !self.stream.occlusion_open() {
            self.restart_span();
        }
        // A draw that is one draw of one pipeline variant into the open pass, with nothing made for it alone (copies, decoded or
        // staged vertices and indices, passes ahead) and no writes the next draw's planning would order, may be repeated.
        let simple = repeatable
            && vertex_direct
            && repeat_xf.is_some()
            && specs.len() == 1
            && const_passes.len() == 1
            && pulled_run.is_none()
            && tess_run.is_none()
            && capture_run.is_none()
            && self.restart_list.is_none()
            && early.is_none()
            && ms_slots.is_none()
            && self.view_only.is_none()
            && self.dst_views.is_empty()
            && self.tile_views.is_empty()
            && self.snapshots.is_empty()
            && self.view_snapshots.is_empty()
            && !self.xfb_counting()
            && !self.statistics_queries_active()
            && self.exact_occ.is_none()
            && !pipe.groups.iter().any(|g| g.entries.iter().any(|e| e.writable || e.kind == EntryKind::BufferedTexelBuffer));
        let capture = capture && vertex_direct && !recs.is_empty() && self.dst_views.is_empty() && self.tile_views.is_empty();
        if capture {
            self.make_template(&pipe, groups, &vl, indexed, params_read, lanes, pulled_spec, recs);
        } else {
            self.template_refused();
        }
        if !capture && template::stats_on() {
            let reads_past = pulled_run.is_some() && self.vertices_past_buffers(&vl, range);
            template::reason(if !self.templatable_now(&pipe, indexed) {
                "pipeline"
            } else if self.draw_is_fan(g) {
                "fan"
            } else if pulled_run.is_some() {
                self.pull_reason(g, reads_past)
            } else if !vertex_direct {
                "vertex buffers not direct"
            } else if repeat_xf.is_none() {
                "nothing drawn"
            } else if specs.len() != 1 {
                "specs"
            } else if const_passes.len() != 1 {
                "constant passes"
            } else if tess_run.is_some() || capture_run.is_some() {
                "passes ahead"
            } else if self.restart_list.is_some() {
                "restart"
            } else if early.is_some() {
                "early tests"
            } else if ms_slots.is_some() || self.view_only.is_some() {
                "ms / view"
            } else if !self.dst_views.is_empty() || !self.tile_views.is_empty() {
                "dst views"
            } else if !self.snapshots.is_empty() {
                "buffer snapshots"
            } else if !self.view_snapshots.is_empty() {
                "image snapshots"
            } else if self.xfb_counting() || self.statistics_queries_active() {
                "xfb / statistics"
            } else {
                "writable entries"
            });
        }
        self.repeat = None;
        if simple {
            template::count(template::SIMPLE);
        }
        if simple {
            if let Some(gs) = pipe.groups.iter().find(|g| g.with_state) {
                if let Some(Some((bind_group, offsets))) = self.applied.groups.get(gs.group as usize) {
                    let draw = gs.draw_bytes > 0;
                    let offsets = offsets[..offsets.len().saturating_sub(1 + usize::from(draw))].to_vec();
                    self.repeat = Some(Repeat {
                        pipe: pipe.clone(),
                        bound: self.gfx.as_ref().map_or(0, |p| Arc::as_ptr(p) as usize),
                        indexed,
                        params: params_read,
                        stamp: (self.stream.pass_serial(), self.stream.pass_command_count()),
                        xf: repeat_xf.unwrap_or(ViewportXform::new(-1.0, [0.0; 4], [0.0; 4], (0.0, 0.0))),
                        group: gs.group,
                        bind_group: *bind_group,
                        offsets,
                        state_buf: self.last_state.0,
                        draw,
                    });
                }
            }
        }
    }

    /// Repeats the draw before (see [`Repeat`]) when it may: the state record of this draw (its push constants and
    /// parameters) is made and bound, and the draw command is issued into the open pass. `false`: the draw is made in full.
    fn draw_repeat(&mut self, pipe: &Arc<Pipeline>, indexed: bool, emit: &impl Fn(&mut Self, bool)) -> bool {
        // (`VK_TWILIGHT_REPEAT=0`: every draw is made in full.)
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VK_TWILIGHT_REPEAT").is_none_or(|v| v != "0")) {
            return false;
        }
        let Some(r) = self.repeat.take() else { return false };
        // (A draw whose indices primitive restart rewrites is made in full: the draw before was made with indices of its own.)
        if self.restart_list.is_some() {
            return false;
        }
        let bound = self.gfx.as_ref().map_or(0, |p| Arc::as_ptr(p) as usize);
        // (A draw with robust vertex access whose fetches are not proven in range is pulled.)
        if matches!(&pipe.kind, Kind::Graphics(g) if self.robust_pull(g)) {
            return false;
        }
        if r.indexed != indexed
            || r.bound != bound
            || !Arc::ptr_eq(&r.pipe, pipe)
            || r.stamp != (self.stream.pass_serial(), self.stream.pass_command_count())
            || !self.stream.render_pass_open()
        {
            return false;
        }
        if !r.params {
            self.draw_params = [0; 3];
        }
        let draw_bytes = if r.draw { pipe.draw_bytes() } else { 0 };
        let (state_buf, state_off, draw_off) = match self.repeat_state(pipe, r.xf, draw_bytes) {
            Some(at) => at,
            None => self.state_slot(pipe, 0, r.xf, draw_bytes),
        };
        if state_buf != r.state_buf {
            return false;
        }
        let tail = [draw_off as u32, state_off as u32];
        if let Some(dynamic_offsets) = self.applied.bind_group(r.group, r.bind_group, &r.offsets, &tail[usize::from(!r.draw)..]) {
            self.stream.pass_command(Command::SetBindGroup { index: r.group, group: r.bind_group, dynamic_offsets });
        }
        emit(self, false);
        self.repeat = Some(Repeat { stamp: (self.stream.pass_serial(), self.stream.pass_command_count()), ..r });
        true
    }

    /// Viewport `i` of a draw with the pipeline `g`.
    /// The image of the depth attachment of the active subpass, when its format has a depth aspect.
    /// Whether the depth attachment of the subpass holds depths rounded to its format's steps (the image or the image its view aliases:
    /// see `Image::holds_rounded_depth`).
    fn depth_holds_rounded(&self) -> bool {
        let Some(a) = self.rp.as_ref() else { return false };
        let Some(v) = a.rp.subpasses.get(a.subpass).and_then(|sp| a.views.get(sp.depth.and_then(|r| r.used())?)) else { return false };
        v.target().holds_rounded_depth() || v.image.holds_rounded_depth()
    }

    fn depth_image(&self) -> Option<Arc<Image>> {
        let a = self.rp.as_ref()?;
        let sp = a.rp.subpasses.get(a.subpass)?;
        let v = a.views.get(sp.depth.and_then(|r| r.used())?)?;
        v.info.gpu.has_depth().then(|| v.target().clone())
    }

    /// Stores the depth of the float depth image `img` in `range`, for `VK_EXT_depth_range_unrestricted` (`None`: as a plain image does;
    /// see [`crate::depthrange`]); ends the open pass when it converts the image.
    fn set_depth_range(&mut self, img: &Arc<Image>, range: Option<Range>) {
        let from = img.range();
        if from == range || range.is_some() && !crate::depthrange::can_range(img) {
            return;
        }
        crate::depthrange::convert(self.dev, self.stream, img, from, range);
        img.set_range(range);
    }

    /// Gives the variants `specs` of a draw to a ranged depth image (`width` wide, a power of 2) the clamp of the hardware's bias in the
    /// range: the bias is in the stored depth, where the constant's steps and the slope's part scale with the depth, but the clamp
    /// `clamp` is the application's, divided by the width.
    fn range_bias_clamp(g: &crate::pipeline::Graphics, specs: &mut [(VariantKey, u32, bool)], clamp: f32, width: f32) {
        let in_range = (clamp / width).to_bits();
        let dynamic_bias = g.dynamic.depth_bias || g.dynamic.depth_bias_enable;
        for (k, _, _) in specs.iter_mut() {
            if !dynamic_bias {
                k.bias = (g.static_bias.0.round() as i32, g.static_bias.1.to_bits(), 0);
            }
            k.bias.2 = in_range;
            k.bias_ranged = true;
        }
    }

    /// Ranges the float depth image `img` so that it holds the depths `low` to `high`: its range is widened when it holds fewer.
    fn cover_depth(&mut self, img: &Arc<Image>, low: f32, high: f32) {
        let range = match img.range() {
            Some(r) if r.covers(low, high) => return,
            Some(r) => r.widened(low, high),
            None => Range::covering(low, high),
        };
        self.set_depth_range(img, Some(range));
    }

    /// The depth `depth` as the depth image `img` stores a clear value: ranged first when `clears` and the depth is one a plain image
    /// cannot hold; a plain image's is limited to 0 to 1.
    fn stored_depth(&mut self, img: &Arc<Image>, depth: f32, clears: bool) -> f32 {
        if !img.info.gpu.has_depth() {
            return depth;
        }
        if clears && crate::depthrange::outside(depth) {
            self.cover_depth(img, depth, depth);
        }
        match img.range() {
            Some(r) => r.store(depth).clamp(0.0, 1.0),
            None => {
                let stored = formats::quantize_depth(img.info.vk, depth.clamp(0.0, 1.0));
                // (A clear between the format's steps is one that unrounded fragments would miss: the draws into the image round theirs.)
                if clears {
                    img.note_rounded_depth(stored == depth);
                }
                stored
            }
        }
    }

    /// The clear values of a render pass with the depths stored as their attachments store them (see [`Exec::stored_depth`]).
    fn range_clears(&mut self, rp: &RenderPass, views: &[Arc<ImageView>], clears: &[VkClearValue]) -> Vec<VkClearValue> {
        let mut out = clears.to_vec();
        for (idx, att) in rp.attachments.iter().enumerate() {
            let (Some(view), Some(clear)) = (views.get(idx), out.get_mut(idx)) else { continue };
            if !att.info.gpu.has_depth() {
                continue;
            }
            let img = view.target().clone();
            // SAFETY: a clear value for a depth/stencil attachment holds a depth/stencil value.
            let value = unsafe { clear.depthStencil };
            let depth = self.stored_depth(&img, value.depth, att.load_op == VK_ATTACHMENT_LOAD_OP_CLEAR);
            clear.depthStencil = VkClearDepthStencilValue { depth, stencil: value.stencil };
        }
        out
    }

    /// Two depth images a copy moves texels between hold the depth the same way: a plain image is ranged to match a ranged one, and two
    /// ranged ones are given the range that holds both (a copy moves the stored values, or reads and writes the depth itself).
    fn match_depth_range(&mut self, a: &Arc<Image>, b: &Arc<Image>) {
        if a.range() == b.range() || !crate::depthrange::can_range(a) || !crate::depthrange::can_range(b) {
            return;
        }
        let range = match (a.range(), b.range()) {
            (Some(x), Some(y)) => Some(x.widened(y.lo(), y.hi())),
            (x, y) => x.or(y),
        };
        self.set_depth_range(a, range);
        self.set_depth_range(b, range);
    }

    /// Ranges the float depth image `dst` for the depths a copy into `aspects` brings in, when the application may use depths beyond 0
    /// to 1 (`VK_EXT_depth_range_unrestricted`): `known` is the lowest and the highest depth the data holds, `None` when its depths
    /// are not known (they may reach [`crate::depthrange::UNKNOWN_REACH`]).
    fn range_copied_depths(&mut self, dst: &Arc<Image>, aspects: VkImageAspectFlags, known: Option<(f32, f32)>) {
        if aspects & VK_IMAGE_ASPECT_DEPTH_BIT == 0 || !crate::depthrange::can_range(dst) || !self.dev.enabled.has_extension("VK_EXT_depth_range_unrestricted") {
            return;
        }
        let (low, high) = known.unwrap_or((0.0, crate::depthrange::UNKNOWN_REACH));
        if crate::depthrange::outside(low) || crate::depthrange::outside(high) {
            self.cover_depth(dst, low, high);
        }
    }

    /// [`Exec::range_copied_depths`] for the depths of the buffer region `r`: read from the host's copy of the memory when it is the
    /// buffer's contents, unknown when the GPU wrote them.
    fn range_for_buffer_depths(&mut self, src: &Arc<Buffer>, dst: &Arc<Image>, r: &VkBufferImageCopy) {
        let sub = r.imageSubresource;
        if sub.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT == 0 || !crate::depthrange::can_range(dst) || !self.dev.enabled.has_extension("VK_EXT_depth_range_unrestricted") {
            return;
        }
        let known = src.binding().filter(|sb| sb.memory.is_host_visible() && !src.gpu_dirty.load(std::sync::atomic::Ordering::SeqCst)).map(|sb| {
            let layers = u64::from(if sub.layerCount == VK_REMAINING_ARRAY_LAYERS { dst.array_layers - sub.baseArrayLayer } else { sub.layerCount });
            let (w, h) = (u64::from(r.imageExtent.width), u64::from(r.imageExtent.height));
            let row = if r.bufferRowLength == 0 { w } else { u64::from(r.bufferRowLength) };
            let rows = if r.bufferImageHeight == 0 { h } else { u64::from(r.bufferImageHeight) };
            let texels = (layers.saturating_sub(1) * rows + h.saturating_sub(1)) * row + w;
            // (A memory that was never mapped holds zeros.)
            sb.memory
                .with_shadow(sb.offset + r.bufferOffset, (texels * 4) as usize, |bytes| {
                    let mut bounds: Option<(f32, f32)> = None;
                    for layer in 0..layers {
                        for y in 0..h {
                            let at = ((layer * rows + y) * row * 4) as usize;
                            for x in bytes[at..at + (w * 4) as usize].chunks_exact(4) {
                                let d = f32::from_le_bytes([x[0], x[1], x[2], x[3]]);
                                if !d.is_nan() {
                                    bounds = Some(bounds.map_or((d, d), |(lo, hi)| (lo.min(d), hi.max(d))));
                                }
                            }
                        }
                    }
                    bounds.unwrap_or((0.0, 0.0))
                })
                .unwrap_or((0.0, 0.0))
        });
        self.range_copied_depths(dst, sub.aspectMask, known);
    }

    /// `vkCmdClearAttachments`' attachments with the depth clear values stored as the depth attachment stores them.
    fn range_attachment_clears(&mut self, attachments: &[VkClearAttachment]) -> Vec<VkClearAttachment> {
        let img = self.depth_image();
        attachments
            .iter()
            .map(|ca| {
                let mut ca = *ca;
                if let (Some(img), true) = (img.as_ref(), ca.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT != 0) {
                    // SAFETY: a depth/stencil clear holds a depth/stencil value.
                    let v = unsafe { ca.clearValue.depthStencil };
                    ca.clearValue.depthStencil = VkClearDepthStencilValue { depth: self.stored_depth(img, v.depth, true), stencil: v.stencil };
                }
                ca
            })
            .collect()
    }

    fn viewport_at(&self, g: &crate::pipeline::Graphics, i: usize) -> Option<VkViewport> {
        if g.dynamic.viewport { self.viewports.get(i) } else { g.static_viewports.get(i) }.copied()
    }

    /// Scissor rectangle `i` of a draw with the pipeline `g`.
    fn scissor_at(&self, g: &crate::pipeline::Graphics, i: usize) -> Option<VkRect2D> {
        if g.dynamic.scissor { self.scissors.get(i) } else { g.static_scissors.get(i) }.copied()
    }

    fn set_stencil(&mut self, faces: VkStencilFaceFlags, f: impl Fn(&mut StencilValues)) {
        if faces & VK_STENCIL_FACE_FRONT_BIT != 0 {
            f(&mut self.stencil[0]);
        }
        if faces & VK_STENCIL_FACE_BACK_BIT != 0 {
            f(&mut self.stencil[1]);
        }
    }

    /// The steps (stencil bit, value it takes) a draw with the pipeline `g` is made of when its fragment shader exports the
    /// stencil reference (`None`: the draw is one step), see [`stencil_export::steps`].
    fn stencil_export_steps(&self, g: &crate::pipeline::Graphics) -> Vec<Option<(u32, u32)>> {
        let on = if g.dynamic.stencil_test_enable { self.dynamic.stencil_test.unwrap_or(g.stencil_test) && g.has_stencil } else { g.stencil_test };
        if !g.exports_stencil || !on {
            return vec![None];
        }
        let ops = if g.dynamic.stencil_op { [0, 1].map(|i| self.dynamic.stencil_ops[i].unwrap_or(g.static_stencil_ops[i])) } else { g.static_stencil_ops };
        let [front, back] = self.stencil_values(g);
        stencil_export::steps([(ops[0], front.read, front.write), (ops[1], back.read, back.write)])
    }

    /// The pipeline variants (with their stencil reference) that make up a draw with the pipeline `g`.
    ///
    /// WebGPU has one stencil read mask, write mask and reference for both faces. A triangle draw with stencil
    /// testing and no culling whose faces differ in them is drawn twice: front faces with the front values (back
    /// faces culled), then back faces with the back values. When one face is culled, that face's values apply to the
    /// other; points and lines use the front values.
    /// The stencil masks and reference of the front and the back face of a draw with the pipeline `g`.
    fn stencil_values(&self, g: &crate::pipeline::Graphics) -> [StencilValues; 2] {
        let value = |i: usize| StencilValues {
            read: if g.dynamic.stencil_compare_mask { self.stencil[i].read } else { g.static_stencil[i].read },
            write: if g.dynamic.stencil_write_mask { self.stencil[i].write } else { g.static_stencil[i].write },
            reference: if g.dynamic.stencil_reference { self.stencil[i].reference } else { g.static_stencil[i].reference },
        };
        [value(0), value(1)]
    }

    /// The early depth and stencil tests of a draw whose variant is `key`, as the words from `vk_shader::DST_EARLY_WORD` of the state
    /// buffer say them (the fragment module of a pipeline with [`crate::pipeline::Early`] makes them against the copies of the
    /// attachments, and that of one with post-depth coverage tests the samples of the pixel with them). `None`: the draw has no test to
    /// make (or the attachment cannot be tested: a depth stored in a range).
    fn early_words(&self, g: &crate::pipeline::Graphics, key: &VariantKey) -> Option<[u32; 3]> {
        use vk_shader::{DST_EARLY_BITS_SHIFT, DST_EARLY_DEPTH, DST_EARLY_OP_SHIFT, DST_EARLY_STENCIL};
        (g.early.is_some() || g.post_depth).then_some(())?;
        let a = self.rp.as_ref()?;
        let sp = a.rp.subpasses.get(a.subpass)?;
        let view = a.views.get(sp.depth.and_then(|r| r.used())?)?;
        let d = &key.dynamic;
        let mut words = [0u32; 3];
        // (A compare function is the Vulkan compare operation plus one.)
        let depth_on = d.depth_test.unwrap_or(g.static_depth.0) && g.has_depth && view.info.gpu.has_depth() && view.target().range().is_none();
        if depth_on {
            let op = d.depth_compare.map_or(g.static_depth.2 as u32, |c| c as u32 - 1);
            // (A normalized depth is compared as the integer it is stored as.)
            let bits = match view.info.vk {
                VK_FORMAT_D16_UNORM | VK_FORMAT_D16_UNORM_S8_UINT => 16,
                VK_FORMAT_X8_D24_UNORM_PACK32 | VK_FORMAT_D24_UNORM_S8_UINT => 24,
                _ => 0,
            };
            words[0] |= DST_EARLY_DEPTH | (op & 7) << DST_EARLY_OP_SHIFT | bits << DST_EARLY_BITS_SHIFT;
        }
        if d.stencil_test.unwrap_or(g.stencil_test) && g.has_stencil && view.info.gpu.has_stencil() {
            let ops = d.stencil_ops.unwrap_or(g.static_stencil_ops);
            let values = self.stencil_values(g);
            words[0] |= DST_EARLY_STENCIL;
            for face in 0..2 {
                words[1 + face] = (ops[face].compare as u32 - 1) & 7 | (values[face].reference & 0xff) << 8 | (values[face].read & 0xff) << 16;
            }
        }
        (words[0] != 0).then_some(words)
    }

    fn stencil_passes(&self, g: &crate::pipeline::Graphics, mut key: VariantKey) -> Vec<(VariantKey, u32)> {
        let on = if g.dynamic.stencil_test_enable { self.dynamic.stencil_test.unwrap_or(g.stencil_test) && g.has_stencil } else { g.stencil_test };
        if !on {
            return vec![(key, 0)];
        }
        let [front, back] = self.stencil_values(g);
        let masked = |mut k: VariantKey, v: StencilValues, cull: u8| {
            k.stencil_masks = (v.read, v.write);
            k.cull = cull;
            (k, v.reference)
        };
        let topology = key.dynamic.topology.unwrap_or(g.base.primitive.topology);
        let triangles = matches!(topology, gpu::PrimitiveTopology::TriangleList | gpu::PrimitiveTopology::TriangleStrip);
        match key.dynamic.cull.unwrap_or(g.base.primitive.cull_mode) {
            _ if !triangles => vec![masked(key, front, 0)],
            gpu::CullMode::Front => vec![masked(key, back, 0)],
            gpu::CullMode::Back => vec![masked(key, front, 0)],
            gpu::CullMode::None if front == back => vec![masked(key, front, 0)],
            gpu::CullMode::None => {
                key.cull = 0;
                // Cull back faces for the front values, then front faces for the back values.
                vec![masked(key.clone(), front, 2), masked(key, back, 1)]
            }
        }
    }

    /// `data` in GPU memory for the commands recorded next, usable as `usage` (the arena has all the buffer usages a
    /// draw needs, larger data gets a buffer of its own).
    fn stage_data(&mut self, data: &[u8], usage: u32) -> (BufferId, u64) {
        if data.len() <= 1 << 20 {
            return self.stream.stage(data, 4);
        }
        let b = self.stream.temp_buffer("vk staged", data.len() as u64, usage | gpu::buffer_usage::COPY_DST);
        // (In writes the transport takes: see `memory::UPLOAD_CHUNK`.)
        for (i, piece) in data.chunks(crate::memory::UPLOAD_CHUNK).enumerate() {
            self.dev.adapter.write_buffer(b, (i * crate::memory::UPLOAD_CHUNK) as u64, piece);
        }
        (b, 0)
    }

    /// The vertex data of `buf` at `off` for a binding with `stride` (not a multiple of 4), repacked to the next
    /// multiple of 4 as WebGPU needs. A direct draw copies the elements it fetches (placed where an element's index
    /// puts it), others the whole binding. `reach` is how many bytes of a vertex the attributes read (the last element
    /// needs no more than that to exist). `None` when the data is not in host-written memory.
    fn repacked_vertices(&mut self, buf: &Arc<Buffer>, off: u64, stride: u32, reach: u64, instance: bool, range: Option<[u32; 4]>) -> Option<(BufferId, u64)> {
        let (stride, padded) = (stride as usize, stride.next_multiple_of(4) as usize);
        let rest = buf.size.saturating_sub(off);
        let avail = if rest >= reach { ((rest - reach) / stride as u64 + 1) as usize } else { 0 };
        let (first, count) = match range {
            Some([_, _, fi, ni]) if instance => (fi as usize, ni as usize),
            Some([fv, nv, ..]) => (fv as usize, nv as usize),
            None => (0, avail),
        };
        let count = count.min(avail.saturating_sub(first));
        let mut out = vec![0u8; ((first + count) * padded).max(4)];
        if count > 0 {
            // (The last element may be cut short by the end of the buffer.)
            let len = ((count * stride) as u64).min(rest.saturating_sub((first * stride) as u64)) as usize;
            let src = buf.host_bytes(off + (first * stride) as u64, len)?;
            for e in 0..count {
                let part = stride.min(src.len().saturating_sub(e * stride));
                out[(first + e) * padded..][..part].copy_from_slice(&src[e * stride..][..part]);
            }
        }
        Some(self.stage_data(&out, gpu::buffer_usage::VERTEX))
    }

    /// Whether a draw without indices fetches vertex data from past the end of a buffer it binds natively (WebGPU
    /// rejects such a draw).
    fn vertices_past_buffers(&self, vl: &crate::pipeline::VertexLayout, range: Option<[u32; 4]>) -> bool {
        let Some([first_vertex, vertices, first_instance, instances]) = range else { return false };
        vl.bindings.iter().enumerate().any(|(slot, &vb)| {
            let Some(Some((buf, off))) = self.vbufs.get(vb as usize) else { return false };
            if vl.convert.get(slot).is_some_and(|c| c.is_some()) || vl.reach[slot] == 0 {
                return false;
            }
            let (first, count) = if vl.buffers[slot].step_instance { (first_instance, instances) } else { (first_vertex, vertices) };
            if count == 0 {
                return false;
            }
            let stride = match vl.repack.get(slot).copied() {
                Some(s) if s != 0 => u64::from(s),
                _ => vl.buffers[slot].array_stride,
            };
            let needed = (u64::from(first) + u64::from(count) - 1) * stride + vl.reach[slot];
            off + vl.shifts.get(slot).copied().unwrap_or(0) + needed > buf.gpu_size()
        })
    }

    /// A bound index range (`vkCmdBindIndexBuffer2`'s `size`) that the draw reads past: the indices past the range read
    /// zero (robust access), so the draw reads a copy of the range padded with zeros. `None` when the draw stays in
    /// the range, or the indices are not in host-written memory.
    fn bounded_indices(&mut self, args: Option<TessArgs>) -> Option<(BufferId, u64)> {
        const LIMIT: u64 = 64 << 20;
        let (buf, off, ty) = self.index.clone()?;
        let rest = buf.size.saturating_sub(off);
        if self.index_size >= rest {
            return None;
        }
        let each = match ty {
            VK_INDEX_TYPE_UINT16 => 2,
            VK_INDEX_TYPE_UINT32 => 4,
            _ => 1,
        };
        // (An indirect draw may read as far as the buffer goes.)
        let needed = match args {
            Some(a) if a.indexed => (u64::from(a.first_index) + u64::from(a.count)) * each,
            _ => rest,
        };
        if needed <= self.index_size || needed > LIMIT {
            return None;
        }
        let mut data = buf.host_bytes(off, self.index_size as usize)?;
        data.resize(needed.next_multiple_of(4) as usize, 0);
        Some(self.stage_data(&data, gpu::buffer_usage::INDEX))
    }

    /// A non-indexed triangle fan as an indexed triangle list.
    fn fan_draw(&mut self, first_vertex: u32, vertex_count: u32, instance_count: u32, first_instance: u32) {
        if vertex_count < 3 {
            return;
        }
        let mut idx: Vec<u8> = Vec::with_capacity((vertex_count as usize - 2) * 12);
        for i in 1..vertex_count - 1 {
            // The triangle (0, i, i + 1) starting at i: WebGPU's flat attributes come from the first vertex, and a fan's
            // is the vertex after its center.
            for v in [i, i + 1, 0] {
                idx.extend_from_slice(&(first_vertex + v).to_le_bytes());
            }
        }
        let (buffer, offset) = self.stage_data(&idx, gpu::buffer_usage::INDEX);
        self.stream.pass_command(Command::SetIndexBuffer { buffer, format: IndexFormat::Uint32, offset, size: None });
        self.applied.index = None;
        self.stream.pass_command(Command::DrawIndexed {
            index_count: (vertex_count - 2) * 3,
            instance_count,
            first_index: 0,
            base_vertex: 0,
            first_instance,
        });
    }

    /// The indexed draw with the bound state.
    fn indexed_draw(&mut self, index_count: u32, instance_count: u32, first_index: u32, vertex_offset: i32, first_instance: u32) {
        if let Some(cut) = self.serial_cut(true).filter(|c| instance_count > 1 || matches!(c, Cut::Primitives { per, .. } if index_count > *per)) {
            let mut first = true;
            for instance in 0..instance_count {
                for (at, count, flip) in Self::cut_pieces(cut, index_count) {
                    self.serial_break(std::mem::take(&mut first));
                    self.flip_winding = flip;
                    self.plain_indexed_draw(count, 1, first_index + at, vertex_offset, first_instance + instance);
                }
            }
            self.flip_winding = false;
            return;
        }
        self.plain_indexed_draw(index_count, instance_count, first_index, vertex_offset, first_instance);
    }

    fn plain_indexed_draw(&mut self, index_count: u32, instance_count: u32, first_index: u32, vertex_offset: i32, first_instance: u32) {
        // (A tessellated draw of more instances than its passes hold is made as draws of fewer: see `tess_instance_room`.)
        if let Some(room) = self.tess_instance_room(index_count).filter(|&r| r > 0 && r < instance_count) {
            diag(&format!("a draw of {instance_count} instances is made as draws of {room} for its intermediate storage"));
            for done in (0..instance_count).step_by(room as usize) {
                self.plain_indexed_draw(index_count, room.min(instance_count - done), first_index, vertex_offset, first_instance + done);
            }
            return;
        }
        self.tess_args = Some(TessArgs {
            indexed: true,
            count: index_count,
            instances: instance_count,
            first_vertex: 0,
            first_instance,
            first_index,
            vertex_offset,
        });
        self.instance_room = None;
        if !self.forced_cut(true, index_count) {
            self.draw(true, |ex, fan| {
                if fan {
                    ex.fan_draw_indexed(index_count, instance_count, first_index, vertex_offset, first_instance);
                    return;
                }
                ex.stream.pass_command(Command::DrawIndexed { index_count, instance_count, first_index, base_vertex: vertex_offset, first_instance });
            });
        }
        // (Passes that could not hold the draw drew nothing of it: it is made as draws that fit.)
        let cuts = self.draw_cut(index_count, instance_count, true, first_index);
        self.draw_pieces(cuts, true, first_index, vertex_offset, first_instance);
    }

    /// An indexed triangle fan as an indexed triangle list. The indices are read from the host copy of the index
    /// buffer (fans are not native to WebGPU and primitive restart is not applied to them).
    fn fan_draw_indexed(&mut self, index_count: u32, instance_count: u32, first_index: u32, vertex_offset: i32, first_instance: u32) {
        if index_count < 3 {
            return;
        }
        let Some((buffer, offset, ty)) = self.index.clone() else {
            diag("indexed draw without an index buffer");
            return;
        };
        let size: u64 = match ty {
            VK_INDEX_TYPE_UINT16 => 2,
            VK_INDEX_TYPE_UINT32 => 4,
            _ => 1,
        };
        let Some(bytes) = buffer.host_bytes(offset + first_index as u64 * size, index_count as usize * size as usize) else {
            diag("indexed triangle fans need host-written indices");
            return;
        };
        let at = |i: usize| -> u32 {
            match size {
                2 => u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]) as u32,
                4 => u32::from_le_bytes([bytes[i * 4], bytes[i * 4 + 1], bytes[i * 4 + 2], bytes[i * 4 + 3]]),
                _ => bytes[i] as u32,
            }
        };
        let mut idx: Vec<u8> = Vec::with_capacity((index_count as usize - 2) * 12);
        for i in 1..index_count as usize - 1 {
            for v in [i, i + 1, 0] {
                idx.extend_from_slice(&at(v).to_le_bytes());
            }
        }
        let (staged, at_offset) = self.stage_data(&idx, gpu::buffer_usage::INDEX);
        self.stream.pass_command(Command::SetIndexBuffer { buffer: staged, format: IndexFormat::Uint32, offset: at_offset, size: None });
        self.applied.index = None;
        self.stream.pass_command(Command::DrawIndexed {
            index_count: (index_count - 2) * 3,
            instance_count,
            first_index: 0,
            base_vertex: vertex_offset,
            first_instance,
        });
    }

    /// The invocations of a workgroup of the bound compute pipeline.
    fn local_invocations(&self) -> u64 {
        match self.compute.as_ref().map(|p| &p.kind) {
            Some(Kind::Compute(_, local)) => *local,
            _ => 0,
        }
    }

    /// A dispatch of `groups` workgroups from `base`. WebGPU runs at most `max_compute_workgroups_per_dimension` in a dimension
    /// and has no base: the dispatch is made of pieces, each shifted by the base the shaders add to their workgroup ids
    /// (and told the whole dispatch's size for `gl_NumWorkGroups`).
    fn dispatch(&mut self, base: [u32; 3], groups: [u32; 3]) {
        let limit = self.dev.adapter.limits().max_compute_workgroups_per_dimension.clamp(1, u64::from(u32::MAX)) as u32;
        let pieces = |n: u32| -> Vec<(u32, u32)> {
            let mut out = Vec::new();
            let mut at = 0;
            while at < n {
                let count = (n - at).min(limit);
                out.push((at, count));
                at += count;
            }
            if out.is_empty() {
                out.push((0, 0));
            }
            out
        };
        // (Workgroup memory in a buffer: as many workgroups at a time as it has parts for, each piece on memory of zeros.)
        let memory = self.compute.as_ref().map_or(0, |p| p.workgroup_memory);
        let slots = if memory > 0 { (self.dev.workgroup_buffer_bytes() / u64::from(memory)).clamp(1, u64::from(limit)) as u32 } else { limit };
        let across = |n: u32, most: u32| -> Vec<(u32, u32)> {
            if most >= limit {
                return pieces(n);
            }
            (0..n.div_ceil(most)).map(|k| (k * most, most.min(n - k * most))).collect()
        };
        let shifted = base != [0; 3] || memory > 0 || groups.iter().any(|&n| n > limit);
        let (row, column) = if memory > 0 { (1, 1) } else { (limit, limit) };
        let mut parts = Vec::new();
        for &(oz, cz) in &across(groups[2], column) {
            for &(oy, cy) in &across(groups[1], row) {
                for &(ox, cx) in &across(groups[0], slots) {
                    parts.push(([base[0] + ox, base[1] + oy, base[2] + oz], [cx, cy, cz]));
                }
            }
        }
        for (i, (from, count)) in parts.into_iter().enumerate() {
            self.dispatch_base = from;
            self.dispatch_groups = if shifted { groups } else { [0; 3] };
            if memory > 0 {
                self.stream.end_pass();
                self.stream.command(Command::ClearBuffer { buffer: self.dev.workgroup_buffer(), offset: 0, size: Some((u64::from(count[0]) * u64::from(memory)).next_multiple_of(4)) });
            }
            // (The pieces after the first only bind the state of their own: the rest was prepared.)
            if !(if i == 0 || memory > 0 { self.prepare_dispatch() } else { self.bind_dispatch_groups() }) {
                break;
            }
            self.stream.pass_command(Command::Dispatch { x: count[0], y: count[1], z: count[2] });
        }
        self.dispatch_base = [0; 3];
        self.dispatch_groups = [0; 3];
        self.count_compute(u64::from(groups[0]) * u64::from(groups[1]) * u64::from(groups[2]) * self.local_invocations());
    }

    /// `pipe` (bound at the bind point `bp`), or the pipeline of its shaders that checks every access of a writable storage block
    /// against the memory bound to the buffer behind it, when one of those is a sparse buffer with parts that have none: a word
    /// of those reads zero and keeps no write in the dispatch or draw that writes it too (`residencyNonResidentStrict`).
    fn with_sparse_checks(&self, pipe: Arc<Pipeline>, bp: usize) -> Arc<Pipeline> {
        if !pipe.keeps_sparse_check() {
            return pipe;
        }
        let holes = pipe.groups.iter().flat_map(|g| g.entries.iter()).filter(|e| e.kind == EntryKind::StorageBuffer && e.writable).any(|e| {
            let Some(b) = self.sets[bp].get(e.set as usize).and_then(|b| b.as_ref()) else { return false };
            let data = lock(&b.set.data);
            let Some((bi, _)) = b.set.layout.find(e.binding) else { return false };
            matches!(data.slots[bi].get(e.element as usize), Some(crate::descriptor::Descriptor::Buffer { buffer, .. }) if buffer.sparse && buffer.has_unbound_parts())
        });
        if holes {
            pipe.sparse_checked().unwrap_or(pipe)
        } else {
            pipe
        }
    }

    /// `pipe` (bound at the bind point `bp`), or the pipeline of its shaders whose storage images are declared in the formats of the
    /// views bound to them, when a view has another format than the declaration with the same kind of texels (the components the
    /// view has are stored, the others dropped): WebGPU takes a storage texture of the format its declaration names.
    fn with_storage_formats(&self, pipe: Arc<Pipeline>, bp: usize) -> Arc<Pipeline> {
        if !pipe.keeps_format_variants() {
            return pipe;
        }
        let mut formats: Vec<(u32, u32, u32)> = Vec::new();
        for g in &pipe.groups {
            for e in g.entries.iter().filter(|e| e.kind == EntryKind::StorageImage) {
                let Some(gpu::BindingType::StorageTexture { format, .. }) = g.desc.entries.iter().find(|x| x.binding == e.slot).map(|x| x.ty) else { continue };
                let Some(bound) = self.sets[bp].get(e.set as usize).and_then(|b| b.as_ref()) else { continue };
                let data = lock(&bound.set.data);
                let Some((bi, _)) = bound.set.layout.find(e.binding) else { continue };
                let Some(crate::descriptor::Descriptor::Image { view: Some(v), .. }) = data.slots[bi].get(e.element as usize) else { continue };
                if v.fits(gpu::BindingType::StorageTexture { format, access: gpu::StorageTextureAccess::WriteOnly, view_dimension: gpu::ViewDimension::D2 }) || v.info.gpu.kind() != format.kind() {
                    continue;
                }
                let Some(declared) = vk_shader::spirv_image_format(v.info.gpu.as_str()) else { continue };
                if !formats.iter().any(|f| f.0 == e.set && f.1 == e.binding) {
                    formats.push((e.set, e.binding, declared));
                }
            }
        }
        if formats.is_empty() {
            return pipe;
        }
        formats.sort_unstable();
        pipe.format_variant(&formats).unwrap_or(pipe)
    }

    /// `pipe` (bound at the bind point `bp`), or the pipeline of its shaders that reads its buffers from the arena, when two writable
    /// storage blocks are bound to overlapping ranges of one buffer: they are one memory in Vulkan, and WebGPU rejects the pass that
    /// binds a range twice as writable storage (the arena holds one copy of a buffer: both blocks reach it).
    /// A storage descriptor may also have a range larger than one WebGPU binding holds (`maxStorageBufferRange` is the specification's
    /// minimum on an adapter whose bindings hold no more, and the range of a descriptor may still pass it: `VK_WHOLE_SIZE` of a larger
    /// buffer): then the pipeline of its shaders with its storage buffers spread over windows (see [`Pipeline::windowed`]), or, when that
    /// one has none (or the block is a dynamic one, which has no windows), the one reading its buffers from the arena, whose windows
    /// reach it (see [`Exec::with_arena_windows`]).
    fn with_alias_safety(&self, pipe: Arc<Pipeline>, bp: usize) -> Arc<Pipeline> {
        if !pipe.keeps_alias_variant() || pipe.arena_buffers {
            return pipe;
        }
        let mut writable: Vec<(u64, u64, u64)> = Vec::new();
        // (So is a storage block bound at an offset WebGPU cannot bind at: the device's `minStorageBufferOffsetAlignment` is smaller
        // than the adapter's, see `instance::STORAGE_OFFSET_ALIGNMENT`, and the arena reaches a block at any offset.)
        let align = u64::from(self.dev.adapter.limits().min_storage_buffer_offset_alignment).max(1);
        let mut misaligned = false;
        // (A block bound as one binding, given a range one binding does not hold; a dynamic one; one the arena's windows do not reach
        // either, which the arena would read as empty: bound as one binding, it reads its first binding's bytes and its length is still
        // the range's, from the state record.)
        let (mut past, mut past_dynamic, mut past_arena) = (false, false, false);
        let reach = (self.dev.bda_arena_limit() * u64::from(self.dev.bda_arena_windows_most())).min(1 << 32);
        for e in pipe.groups.iter().flat_map(|g| g.entries.iter()).filter(|e| e.kind == EntryKind::StorageBuffer) {
            let Some(bound) = self.sets[bp].get(e.set as usize).and_then(|b| b.as_ref()) else { continue };
            let data = lock(&bound.set.data);
            let Some((bi, _)) = bound.set.layout.find(e.binding) else { continue };
            let Some(crate::descriptor::Descriptor::Buffer { buffer, offset, range }) = data.slots[bi].get(e.element as usize) else { continue };
            let start = offset + bound.dynamic_offset(e.binding, e.element);
            misaligned |= start % align != 0;
            let avail = buffer.size.saturating_sub(start);
            let len = if *range == VK_WHOLE_SIZE { avail } else { (*range).min(avail) };
            if e.windows == 0 && len > self.dev.windows.single {
                (past, past_dynamic, past_arena) = (true, past_dynamic || e.dynamic, past_arena || len > reach);
            }
            if e.writable {
                let size = crate::descriptor::bound_size(self.dev, buffer, start, *range, false, e.min_size);
                writable.push((buffer.id, start, start + size));
            }
        }
        let overlap = writable.iter().enumerate().any(|(i, a)| writable[i + 1..].iter().any(|b| a.0 == b.0 && a.1 < b.2 && b.1 < a.2));
        if past && !overlap && !misaligned && !past_dynamic {
            if let Some(w) = pipe.windowed().filter(|w| w.groups.iter().flat_map(|g| g.entries.iter()).any(|e| e.windows > 1)) {
                return w;
            }
        }
        if overlap || misaligned || (past && !past_arena) {
            pipe.alias_safe().unwrap_or(pipe)
        } else {
            pipe
        }
    }

    fn prepare_dispatch(&mut self) -> bool {
        let Some(pipe) = self.compute.clone() else {
            diag("dispatch without a pipeline");
            return false;
        };
        // (The sets of descriptor buffers are what the variants below are chosen by: an offset of a storage block among them too.)
        if self.desc_sets[1].iter().any(Option::is_some) {
            self.resolve_descriptor_buffers(1);
        }
        let pipe = self.with_heap_arrays(pipe);
        let pipe = self.with_storage_formats(pipe, 1);
        let pipe = self.with_sparse_checks(pipe, 1);
        let pipe = self.with_alias_safety(pipe, 1);
        let pipe = self.with_arena_windows(pipe, 1);
        if !matches!(&pipe.kind, Kind::Compute(..)) {
            return false;
        }
        self.draw_params = [0; 3];
        self.resolve_descriptor_buffers(1);
        self.resolve_heap(&pipe.layout, 1);
        // (The buffers the sets bind are read by their bindings, the texel views over them by their mirrors, and the copies of ranges that
        // follow take theirs from the buffers: all ahead of `sync_bda`, so what the dispatches before wrote through the arena has to be in them.)
        self.settle_arena_for(&pipe, 1);
        self.sync_texel_buffers(&pipe, 1);
        self.plan_buffer_scope(&pipe, 1);
        self.view_snapshots.clear();
        self.plan_scaled_ints(&pipe, 1);
        self.plan_depth_decodes(&pipe, 1);
        self.sync_peers(&pipe, 1);
        self.mirror_storage_images(&pipe, 1);
        self.sync_segment_ranges(&pipe, 1);
        self.sync_part_views(&pipe, 1);
        self.sync_bda(&pipe, 1);
        self.plan_bindless(&pipe, 1);
        self.stream.begin_compute_pass();
        self.bind_compute_pipeline(&pipe, true)
    }

    /// The bind groups (with the state of the dispatch's piece) of the compute pipeline, in the pass `prepare_dispatch` opened.
    fn bind_dispatch_groups(&mut self) -> bool {
        match self.compute.clone() {
            Some(pipe) => {
                let pipe = self.with_heap_arrays(pipe);
                let pipe = self.with_storage_formats(pipe, 1);
                let pipe = self.with_sparse_checks(pipe, 1);
                        let pipe = self.with_alias_safety(pipe, 1);
                let pipe = self.with_arena_windows(pipe, 1);
                self.bind_compute_pipeline(&pipe, false)
            }
            None => false,
        }
    }

    fn bind_compute_pipeline(&mut self, pipe: &Arc<Pipeline>, set_pipeline: bool) -> bool {
        let Kind::Compute(p, _) = &pipe.kind else { return false };
        let mask = self.unfilterable_mask(pipe, 1);
        let variant = (mask != 0).then(|| pipe.binding_variant(mask));
        let (mut id, groups) = match variant.as_ref() {
            Some(v) => (v.compute.as_ref().map_or(p.id(), |c| c.id()), &v.groups[..]),
            None => (p.id(), &pipe.groups[..]),
        };
        // (The records that need no emulation have their lookups made by the hardware: `vk_shader::plain_variant`.)
        let plain = self.plain_mask(pipe, 1);
        if let Some(c) = (plain != 0).then(|| pipe.plain_compute(mask, plain)).flatten() {
            id = c.id();
        }
        if set_pipeline {
            self.stream.pass_command(Command::SetComputePipeline(id));
        }
        self.bind_groups(pipe, groups, 1, false, ViewportXform::default()).is_some()
    }

    // -----------------------------------------------------------------------------------------------------------
    // Buffer commands
    // -----------------------------------------------------------------------------------------------------------

    fn copy_buffer(&mut self, src: &Arc<Buffer>, dst: &Arc<Buffer>, regions: &[VkBufferCopy]) {
        if src.gpu().is_none() || dst.gpu().is_none() {
            return;
        }
        for r in regions {
            let size = if r.size == VK_WHOLE_SIZE { src.size.saturating_sub(r.srcOffset) } else { r.size };
            let before = dst.version();
            dst.mark_range_written(r.dstOffset, size);
            crate::vertex_bounds::copied(src, r.srcOffset, dst, r.dstOffset, size, before);
            // (The tail of a buffer whose size is not a multiple of 4 is covered by the rounded-up copy.)
            let tail = r.srcOffset % 4 == 0 && r.dstOffset % 4 == 0 && r.srcOffset + size == src.size && r.dstOffset + size == dst.size;
            let unaligned = r.srcOffset % 4 != 0 || r.dstOffset % 4 != 0 || size % 4 != 0;
            let whole = if unaligned && tail { align_up(size, 4) } else { size };
            // (A buffer of several WebGPU buffers is copied a part at a time.)
            let (mut from, mut to) = (src.pieces(r.srcOffset, whole).into_iter(), dst.pieces(r.dstOffset, whole).into_iter());
            let (mut a, mut b) = (from.next(), to.next());
            while let (Some((s, sa, sn)), Some((d, da, dn))) = (a, b) {
                let n = sn.min(dn);
                if unaligned && !tail {
                    crate::transfer::copy_bytes(self.dev, self.stream, s, sa, d, da, n);
                } else {
                    self.stream.command(Command::CopyBufferToBuffer { src: s, src_offset: sa, dst: d, dst_offset: da, size: n });
                }
                a = if sn > n { Some((s, sa + n, sn - n)) } else { from.next() };
                b = if dn > n { Some((d, da + n, dn - n)) } else { to.next() };
            }
        }
    }

    fn fill_buffer(&mut self, buffer: &Arc<Buffer>, offset: u64, size: u64, data: u32) {
        if buffer.gpu().is_none() {
            return;
        }
        let size = if size == VK_WHOLE_SIZE { buffer.size.saturating_sub(offset) & !3 } else { size };
        if size == 0 || offset % 4 != 0 {
            return;
        }
        // A pattern of at most `FILL_PATTERN` bytes is staged once and copied over the range a piece at a time: a fill of gigabytes
        // costs that much staging, not a copy of itself on the host and two in the GPU process (the write and its staging).
        const FILL_PATTERN: u64 = gpu::ARENA_UPLOAD_MAX as u64;
        let mut staged: Option<(gpu::BufferId, u64, u64)> = None;
        for (gpu, at, n) in buffer.pieces(offset, size) {
            if data == 0 {
                self.stream.command(Command::ClearBuffer { buffer: gpu, offset: at, size: Some(n) });
                continue;
            }
            let (src, src_offset, chunk) = *staged.get_or_insert_with(|| {
                let chunk = size.min(FILL_PATTERN);
                let pattern: Vec<u8> = data.to_le_bytes().iter().copied().cycle().take(chunk as usize).collect();
                let (src, src_offset) = self.stream.stage(&pattern, 4);
                (src, src_offset, chunk)
            });
            let mut done = 0;
            while done < n {
                let len = (n - done).min(chunk);
                self.stream.command(Command::CopyBufferToBuffer { src, src_offset, dst: gpu, dst_offset: at + done, size: len });
                done += len;
            }
        }
        buffer.mark_range_written(offset, size);
    }

    /// The buffer of one piece that holds bytes `[offset, offset + len)` of `buffer` now, and where in it: the part of `buffer` that holds them all, or
    /// a stand-in they are copied to. (Outside a pass: an open pass is ended and the caller resumes it.)
    pub(crate) fn segment_part(&mut self, buffer: &Arc<Buffer>, offset: u64, len: u64) -> Option<(BufferId, u64)> {
        if let Some(part) = buffer.locate(offset, len) {
            return Some(part);
        }
        let proxy = buffer.proxy(offset, len)?;
        self.stream.end_pass();
        self.copy_buffer(buffer, &proxy, &[VkBufferCopy { srcOffset: offset, dstOffset: 0, size: len }]);
        Some((proxy.gpu()?, 0))
    }

    /// The storage and uniform descriptors `pipe` binds whose ranges no one WebGPU buffer holds get stand-ins, with the bytes as they are now; the
    /// stand-ins the shaders may write go back after the draw or the dispatch (see [`Exec::flush_segment_ranges`]).
    fn sync_segment_ranges(&mut self, pipe: &Pipeline, bp: usize) {
        self.flush_segment_ranges();
        // (The texel buffers bound as buffers.)
        let texels: Vec<(u32, u32, u32, bool)> = pipe.groups.iter().flat_map(|g| g.entries.iter()).filter(|e| e.kind == EntryKind::BufferedTexelBuffer).map(|e| (e.set, e.binding, e.element, e.writable)).collect();
        for (set, binding, element, writable) in texels {
            let Some(v) = self.bound_texel(bp, set, binding, element).filter(|v| v.buffer.is_segmented()) else { continue };
            let size = (u64::from(v.texels) * u64::from(v.info.texel_bytes)).max(4).next_multiple_of(4);
            if v.buffer.locate(v.offset, size).is_some() || self.segment_part(&v.buffer, v.offset, size).is_none() {
                continue;
            }
            if writable {
                if let Some(proxy) = v.buffer.proxy_of(v.offset, size) {
                    self.segment_writes.push((proxy, v.buffer.clone(), v.offset, size));
                }
            }
        }
        let entries: Vec<(u32, u32, u32, bool, bool, u32, bool)> = pipe
            .groups
            .iter()
            .flat_map(|g| g.entries.iter())
            .filter(|e| matches!(e.kind, EntryKind::UniformBuffer | EntryKind::StorageBuffer) && e.windows == 0)
            .map(|e| (e.set, e.binding, e.element, e.writable, e.kind == EntryKind::UniformBuffer, e.min_size as u32, e.dynamic))
            .collect();
        for (set, binding, element, writable, uniform, min_size, dynamic) in entries {
            let Some(bound) = self.sets[bp].get(set as usize).and_then(|b| b.as_ref()) else { continue };
            let moved = if dynamic { bound.dynamic_offset(binding, element) } else { 0 };
            let Some((bi, _)) = bound.set.layout.find(binding) else { continue };
            let found = lock(&bound.set.data).slots.get(bi).and_then(|s| s.get(element as usize)).and_then(|d| match d {
                crate::descriptor::Descriptor::Buffer { buffer, offset, range } => Some((buffer.clone(), *offset, *range)),
                _ => None,
            });
            let Some((buffer, offset, range)) = found.filter(|f| f.0.is_segmented()) else { continue };
            // (A dynamic offset can move the range to another of the buffers: the range it names now is bound as a copy, from its start.)
            if dynamic {
                let at = offset + moved;
                let size = crate::descriptor::bound_size(self.dev, &buffer, at, range, uniform, u64::from(min_size));
                let Some(proxy) = buffer.proxy(at, size) else { continue };
                self.stream.end_pass();
                self.copy_buffer(&buffer, &proxy, &[VkBufferCopy { srcOffset: at, dstOffset: 0, size }]);
                let Some(gpu) = proxy.gpu() else { continue };
                self.snapshots.insert((set, binding, element), (gpu, size));
                if writable {
                    self.segment_writes.push((proxy, buffer, at, size));
                }
                continue;
            }
            let size = crate::descriptor::bound_size(self.dev, &buffer, offset, range, uniform, u64::from(min_size));
            if buffer.locate(offset, size).is_some() || self.segment_part(&buffer, offset, size).is_none() {
                continue;
            }
            if writable {
                if let Some(proxy) = buffer.proxy_of(offset, size) {
                    self.segment_writes.push((proxy, buffer, offset, size));
                }
            }
        }
    }

    /// What the shaders wrote to the stand-ins of [`Exec::sync_segment_ranges`] goes to the buffers.
    fn flush_segment_ranges(&mut self) {
        if self.segment_writes.is_empty() {
            return;
        }
        self.stream.end_pass();
        for (proxy, buffer, offset, size) in std::mem::take(&mut self.segment_writes) {
            self.copy_buffer(&proxy, &buffer, &[VkBufferCopy { srcOffset: 0, dstOffset: offset, size }]);
        }
    }

    /// The buffer of one piece with the bytes `[offset, offset + len)` of `buffer` copied to it, and where they are in it (at the rest of `offset`
    /// over 256: the alignment the commands ask of an offset stays).
    pub(super) fn segment_stand_in(&mut self, buffer: &Arc<Buffer>, offset: u64, len: u64) -> Option<(Arc<Buffer>, u64)> {
        let start = offset & !255;
        let end = (offset + len).next_multiple_of(4).min(buffer.gpu_size()).max(offset);
        let proxy = buffer.proxy(start, end - start)?;
        self.stream.end_pass();
        self.copy_buffer(buffer, &proxy, &[VkBufferCopy { srcOffset: start, dstOffset: 0, size: end - start }]);
        Some((proxy, offset - start))
    }

    /// The vertex and index buffers of several WebGPU buffers bound now are replaced by stand-ins; what was bound is returned, to bind again after the draw.
    fn segmented_vertices(&mut self) -> Option<(Vec<Option<(Arc<Buffer>, u64)>>, Option<(Arc<Buffer>, u64, VkIndexType)>)> {
        let segmented = self.vbufs.iter().flatten().any(|(b, _)| b.is_segmented()) || self.index.as_ref().is_some_and(|i| i.0.is_segmented());
        if !segmented {
            return None;
        }
        let saved = (self.vbufs.clone(), self.index.clone());
        let segment = self.dev.windows.segment;
        for slot in 0..self.vbufs.len() {
            let Some((buffer, offset)) = self.vbufs[slot].clone().filter(|(b, _)| b.is_segmented()) else { continue };
            let range = self.vsizes.get(slot).copied().unwrap_or(VK_WHOLE_SIZE);
            let len = buffer.size.saturating_sub(offset).min(range).min(segment - (offset & 255));
            if let Some((proxy, at)) = self.segment_stand_in(&buffer, offset, len) {
                self.vbufs[slot] = Some((proxy, at));
            }
        }
        if let Some((buffer, offset, ty)) = self.index.clone().filter(|i| i.0.is_segmented()) {
            let len = buffer.size.saturating_sub(offset).min(self.index_size).min(segment - (offset & 255));
            if let Some((proxy, at)) = self.segment_stand_in(&buffer, offset, len) {
                self.index = Some((proxy, at, ty));
            }
        }
        Some(saved)
    }

    /// The command with the arguments it reads from a buffer of several WebGPU buffers in a stand-in of one.
    fn segmented_arguments(&mut self, c: &Cmd) -> Option<Cmd> {
        match c {
            Cmd::DrawIndirect { buffer, offset, draw_count, stride } if buffer.is_segmented() => {
                let len = u64::from((*draw_count).max(1) - 1) * u64::from(*stride) + 16;
                let (buffer, offset) = self.segment_stand_in(buffer, *offset, len)?;
                Some(Cmd::DrawIndirect { buffer, offset, draw_count: *draw_count, stride: *stride })
            }
            Cmd::DrawIndexedIndirect { buffer, offset, draw_count, stride } if buffer.is_segmented() => {
                let len = u64::from((*draw_count).max(1) - 1) * u64::from(*stride) + 20;
                let (buffer, offset) = self.segment_stand_in(buffer, *offset, len)?;
                Some(Cmd::DrawIndexedIndirect { buffer, offset, draw_count: *draw_count, stride: *stride })
            }
            Cmd::DrawIndirectCount { buffer, offset, count_buffer, count_offset, max_draw_count, stride, indexed } if buffer.is_segmented() || count_buffer.is_segmented() => {
                let len = u64::from((*max_draw_count).max(1) - 1) * u64::from(*stride) + 20;
                let (args, at) = if buffer.is_segmented() { self.segment_stand_in(buffer, *offset, len.min(buffer.size.saturating_sub(*offset)))? } else { (buffer.clone(), *offset) };
                let (counts, count_at) = if count_buffer.is_segmented() { self.segment_stand_in(count_buffer, *count_offset, 4)? } else { (count_buffer.clone(), *count_offset) };
                Some(Cmd::DrawIndirectCount { buffer: args, offset: at, count_buffer: counts, count_offset: count_at, max_draw_count: *max_draw_count, stride: *stride, indexed: *indexed })
            }
            Cmd::DispatchIndirect { buffer, offset } if buffer.is_segmented() => {
                let (buffer, offset) = self.segment_stand_in(buffer, *offset, 12)?;
                Some(Cmd::DispatchIndirect { buffer, offset })
            }
            _ => None,
        }
    }

    /// `vkCmdCopyBufferToImage` or `vkCmdCopyImageToBuffer` of a region `image` and a buffer of several WebGPU buffers: through a stand-in of one, region
    /// by region (a region of more bytes than one holds is cut in two).
    fn copy_segmented(&mut self, buffer: &Arc<Buffer>, image: &Arc<Image>, r: &VkBufferImageCopy, to_image: bool) {
        let l = Self::buffer_image_layout(image, r);
        // (What the region reaches: the rows and slices past its end, that a pitch leaves room for, are not read or written.)
        let reach = l.row_bytes * l.rows as u64 * u64::from(l.slices.saturating_sub(1)) + l.row_bytes * u64::from(l.block_rows.saturating_sub(1)) + l.width_bytes;
        let bytes = reach.min(buffer.size.saturating_sub(r.bufferOffset));
        if bytes + 256 > self.dev.windows.segment {
            // (The rows and the slices keep their pitch in the parts.)
            let mut first = *r;
            first.bufferRowLength = if r.bufferRowLength != 0 { r.bufferRowLength } else { r.imageExtent.width };
            first.bufferImageHeight = if r.bufferImageHeight != 0 { r.bufferImageHeight } else { r.imageExtent.height };
            let mut second = first;
            if l.slices > 1 {
                let half = l.slices / 2;
                if image.image_type == VK_IMAGE_TYPE_3D {
                    first.imageExtent.depth = half;
                    second.imageExtent.depth = r.imageExtent.depth - half;
                    second.imageOffset.z = r.imageOffset.z + half as i32;
                } else {
                    first.imageSubresource.layerCount = half;
                    second.imageSubresource.layerCount = r.imageSubresource.layerCount - half;
                    second.imageSubresource.baseArrayLayer = r.imageSubresource.baseArrayLayer + half;
                }
                second.bufferOffset = r.bufferOffset + u64::from(half) * l.row_bytes * l.rows as u64;
            } else if l.block_rows <= 1 {
                // (One row of more bytes than one buffer holds: cut across.)
                let (bw, _) = image.info.block_dim();
                let half = (r.imageExtent.width.div_ceil(bw) / 2).max(1);
                let texels = half * bw;
                first.imageExtent.width = texels;
                second.imageExtent.width = r.imageExtent.width - texels;
                second.imageOffset.x = r.imageOffset.x + texels as i32;
                second.bufferOffset = r.bufferOffset + l.width_bytes / u64::from(r.imageExtent.width.div_ceil(bw)) * u64::from(half);
            } else {
                let half = (l.block_rows / 2).max(1);
                let texels = half * l.block_h;
                first.imageExtent.height = texels;
                second.imageExtent.height = r.imageExtent.height - texels;
                second.imageOffset.y = r.imageOffset.y + texels as i32;
                second.bufferOffset = r.bufferOffset + u64::from(half) * l.row_bytes;
            }
            self.copy_segmented(buffer, image, &first, to_image);
            self.copy_segmented(buffer, image, &second, to_image);
            return;
        }
        let Some((proxy, at)) = self.segment_stand_in(buffer, r.bufferOffset, bytes) else { return };
        let inner = VkBufferImageCopy { bufferOffset: at, ..*r };
        if to_image {
            self.copy_buffer_to_image(&proxy, image, &inner);
        } else {
            self.copy_image_to_buffer(image, &proxy, &inner);
            self.copy_buffer(&proxy, buffer, &[VkBufferCopy { srcOffset: at, dstOffset: r.bufferOffset, size: bytes }]);
        }
    }

    /// The parts of `image` that layers `[base, base + count)` are in: the part (the image itself if it has no parts), the layer in it, how many layers
    /// and the first of them counted from `base`.
    fn layer_parts(image: &Arc<Image>, base: u32, count: u32) -> Vec<(Arc<Image>, u32, u32, u32)> {
        let Some(first) = image.parts.first() else { return vec![(image.clone(), base, count, 0)] };
        let count = if count == VK_REMAINING_ARRAY_LAYERS { image.array_layers.saturating_sub(base) } else { count };
        let per = first.array_layers;
        let mut out = Vec::new();
        let mut done = 0;
        while done < count {
            let layer = base + done;
            let i = layer / per;
            let n = (per - layer % per).min(count - done);
            out.push((image.parts[i as usize].clone(), layer % per, n, done));
            done += n;
        }
        out
    }

    /// The pairs of parts of `src` and `dst` that a copy of `count` layers goes between: each part, its layer, the layers and the first counted from the bases.
    fn pair_parts(src: &Arc<Image>, s: u32, dst: &Arc<Image>, d: u32, count: u32) -> Vec<(Arc<Image>, u32, Arc<Image>, u32, u32)> {
        let mut out = Vec::new();
        for (sp, sl, sn, so) in Self::layer_parts(src, s, count) {
            for (dp, dl, dn, d_from) in Self::layer_parts(dst, d + so, sn) {
                let _ = dn;
                out.push((sp.clone(), sl + d_from, dp, dl, dn));
            }
        }
        out
    }

    /// A command on an image of several parts as the commands on its parts.
    fn split_parts(c: &Cmd) -> Option<Vec<Cmd>> {
        match c {
            Cmd::ClearColorImage { image, color, ranges } if !image.parts.is_empty() => Some(
                ranges.iter().flat_map(|r| Self::layer_parts(image, r.baseArrayLayer, r.layerCount).into_iter().map(move |(p, l, n, _)| (p, VkImageSubresourceRange { baseArrayLayer: l, layerCount: n, ..*r })))
                    .map(|(p, r)| Cmd::ClearColorImage { image: p, color: *color, ranges: vec![r] }).collect(),
            ),
            Cmd::ClearDepthStencilImage { image, value, ranges } if !image.parts.is_empty() => Some(
                ranges.iter().flat_map(|r| Self::layer_parts(image, r.baseArrayLayer, r.layerCount).into_iter().map(move |(p, l, n, _)| (p, VkImageSubresourceRange { baseArrayLayer: l, layerCount: n, ..*r })))
                    .map(|(p, r)| Cmd::ClearDepthStencilImage { image: p, value: *value, ranges: vec![r] }).collect(),
            ),
            Cmd::CopyImage { src, dst, regions } if !src.parts.is_empty() || !dst.parts.is_empty() => {
                let mut out = Vec::new();
                for r in regions {
                    let count = r.srcSubresource.layerCount;
                    for (sp, sl, dp, dl, n) in Self::pair_parts(src, r.srcSubresource.baseArrayLayer, dst, r.dstSubresource.baseArrayLayer, count) {
                        let mut region = *r;
                        region.srcSubresource.baseArrayLayer = sl;
                        region.srcSubresource.layerCount = n;
                        region.dstSubresource.baseArrayLayer = dl;
                        region.dstSubresource.layerCount = n;
                        out.push(Cmd::CopyImage { src: sp, dst: dp, regions: vec![region] });
                    }
                }
                Some(out)
            }
            Cmd::BlitImage { src, dst, regions, filter } if !src.parts.is_empty() || !dst.parts.is_empty() => {
                let mut out = Vec::new();
                for r in regions {
                    for (sp, sl, dp, dl, n) in Self::pair_parts(src, r.srcSubresource.baseArrayLayer, dst, r.dstSubresource.baseArrayLayer, r.srcSubresource.layerCount) {
                        let mut region = *r;
                        region.srcSubresource.baseArrayLayer = sl;
                        region.srcSubresource.layerCount = n;
                        region.dstSubresource.baseArrayLayer = dl;
                        region.dstSubresource.layerCount = n;
                        out.push(Cmd::BlitImage { src: sp, dst: dp, regions: vec![region], filter: *filter });
                    }
                }
                Some(out)
            }
            Cmd::ResolveImage { src, dst, regions, mode } if !src.parts.is_empty() || !dst.parts.is_empty() => {
                let mut out = Vec::new();
                for r in regions {
                    for (sp, sl, dp, dl, n) in Self::pair_parts(src, r.srcSubresource.baseArrayLayer, dst, r.dstSubresource.baseArrayLayer, r.srcSubresource.layerCount) {
                        let mut region = *r;
                        region.srcSubresource.baseArrayLayer = sl;
                        region.srcSubresource.layerCount = n;
                        region.dstSubresource.baseArrayLayer = dl;
                        region.dstSubresource.layerCount = n;
                        out.push(Cmd::ResolveImage { src: sp, dst: dp, regions: vec![region], mode: *mode });
                    }
                }
                Some(out)
            }
            Cmd::CopyBufferToImage { src, dst, regions } if !dst.parts.is_empty() => {
                Some(Self::buffer_regions_of_parts(dst, regions).into_iter().map(|(p, r)| Cmd::CopyBufferToImage { src: src.clone(), dst: p, regions: vec![r] }).collect())
            }
            Cmd::CopyImageToBuffer { src, dst, regions } if !src.parts.is_empty() => {
                Some(Self::buffer_regions_of_parts(src, regions).into_iter().map(|(p, r)| Cmd::CopyImageToBuffer { src: p, dst: dst.clone(), regions: vec![r] }).collect())
            }
            _ => None,
        }
    }

    /// The regions of a copy between a buffer and `image` as regions of its parts; the bytes of a layer follow those of the layer before.
    fn buffer_regions_of_parts(image: &Arc<Image>, regions: &[VkBufferImageCopy]) -> Vec<(Arc<Image>, VkBufferImageCopy)> {
        let mut out = Vec::new();
        for r in regions {
            let first = &image.parts[0];
            let one = VkBufferImageCopy { imageSubresource: VkImageSubresourceLayers { baseArrayLayer: 0, layerCount: 1, ..r.imageSubresource }, ..*r };
            let l = Self::buffer_image_layout(first, &one);
            let pitch = l.row_bytes * l.rows as u64;
            for (p, layer, n, from) in Self::layer_parts(image, r.imageSubresource.baseArrayLayer, r.imageSubresource.layerCount) {
                let mut region = *r;
                region.imageSubresource.baseArrayLayer = layer;
                region.imageSubresource.layerCount = n;
                region.bufferOffset = r.bufferOffset + u64::from(from) * pitch;
                out.push((p, region));
            }
        }
        out
    }

    /// The views of an image of several parts that `pipe` binds (the stand-ins of ranges no one part holds) take the texels of the parts; those that the
    /// shaders may write give them back after the draw (see [`Exec::flush_part_views`]).
    /// A draw or dispatch whose descriptors name a view across the textures of an image of several runs the variant of its pipeline that reads
    /// it by hand (see `Pipeline::wide_variant`).
    fn bind_wide_variant(&mut self, c: &Cmd) {
        let compute = matches!(c, Cmd::Dispatch { .. } | Cmd::DispatchIndirect { .. });
        if !compute
            && !matches!(
                c,
                Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::DrawIndirect { .. } | Cmd::DrawIndexedIndirect { .. } | Cmd::DrawIndirectCount { .. } | Cmd::DrawByteCount { .. } | Cmd::DrawMeshTasks { .. } | Cmd::DrawMeshTasksIndirect { .. } | Cmd::DrawMeshTasksIndirectCount { .. }
            )
        {
            return;
        }
        let Some(pipe) = (if compute { self.compute.clone() } else { self.gfx.clone() }) else { return };
        if pipe.wide_source.is_none() {
            return;
        }
        // (Addresses past what one binding of the arena holds.)
        if self.dev.addresses.high_water() > self.dev.bda_arena_limit() && pipe.groups.iter().any(|g| g.with_arena && g.arena_windows <= 1) {
            if let Some(variant) = pipe.arena_variant(self.dev.bda_arena_windows_most()) {
                diag("a pipeline binds the device address arena in windows");
                if compute {
                    self.compute = Some(variant);
                } else {
                    self.gfx = Some(variant);
                }
                return;
            }
        }
        let bp = if compute { VK_PIPELINE_BIND_POINT_COMPUTE as usize } else { VK_PIPELINE_BIND_POINT_GRAPHICS as usize };
        let across = pipe.groups.iter().flat_map(|g| g.entries.iter()).any(|e| {
            matches!(e.kind, EntryKind::SampledImage | EntryKind::CombinedImageSampler | EntryKind::StorageImage | EntryKind::BufferedStorageImage)
                && self.bound_image(bp, e.set, e.binding, e.element).is_some_and(|(v, _)| v.is_some_and(|v| v.parts_of.is_some()))
        });
        if !across {
            return;
        }
        if let Some(variant) = pipe.wide_variant() {
            if compute {
                self.compute = Some(variant);
            } else {
                self.gfx = Some(variant);
            }
        }
    }

    fn sync_part_views(&mut self, pipe: &Pipeline, bp: usize) {
        self.flush_part_views();
        let entries: Vec<(u32, u32, u32, bool)> = pipe.groups.iter().flat_map(|g| g.entries.iter())
            .filter(|e| matches!(e.kind, EntryKind::SampledImage | EntryKind::CombinedImageSampler | EntryKind::StorageImage | EntryKind::BufferedStorageImage | EntryKind::InputAttachment))
            .map(|e| (e.set, e.binding, e.element, matches!(e.kind, EntryKind::StorageImage | EntryKind::BufferedStorageImage))).collect();
        for (set, binding, element, writes) in entries {
            let Some((Some(view), _)) = self.bound_image(bp, set, binding, element) else { continue };
            let Some((image, base)) = view.parts_of.clone() else { continue };
            self.stream.end_pass();
            self.copy_part_view(&view, &image, base, true);
            if writes {
                self.part_views.push(view);
            }
        }
    }

    fn copy_part_view(&mut self, view: &Arc<ImageView>, image: &Arc<Image>, base: u32, into_view: bool) {
        let mut regions = Vec::new();
        let layer_count = view.layer_count.min(view.image.array_layers);
        let (w, h) = (image.extent.width, image.extent.height);
        for mip in 0..image.mip_levels {
            let aspect = view.aspect_mask;
            let at = |layer: u32, n: u32| VkImageSubresourceLayers { aspectMask: aspect, mipLevel: mip, baseArrayLayer: layer, layerCount: n };
            let zero = VkOffset3D { x: 0, y: 0, z: 0 };
            let extent = VkExtent3D { width: (w >> mip).max(1), height: (h >> mip).max(1), depth: 1 };
            regions.push(if into_view {
                VkImageCopy { srcSubresource: at(base, layer_count), srcOffset: zero, dstSubresource: at(0, layer_count), dstOffset: zero, extent }
            } else {
                VkImageCopy { srcSubresource: at(0, layer_count), srcOffset: zero, dstSubresource: at(base, layer_count), dstOffset: zero, extent }
            });
        }
        let c = if into_view {
            Cmd::CopyImage { src: image.clone(), dst: view.image.clone(), regions }
        } else {
            Cmd::CopyImage { src: view.image.clone(), dst: image.clone(), regions }
        };
        for part in Self::split_parts(&c).unwrap_or_default() {
            if let Cmd::CopyImage { src, dst, regions } = &part {
                for r in regions {
                    self.copy_image(src, dst, r);
                }
            }
        }
    }

    fn flush_part_views(&mut self) {
        if self.part_views.is_empty() {
            return;
        }
        self.stream.end_pass();
        for view in std::mem::take(&mut self.part_views) {
            if let Some((image, base)) = view.parts_of.clone() {
                self.copy_part_view(&view, &image, base, false);
            }
        }
    }

    fn copy_query_results(&mut self, pool: &Arc<QueryPool>, first: u32, count: u32, dst: &Arc<Buffer>, offset: u64, stride: u64, flags: VkQueryResultFlags) {
        // (Results in a buffer of several WebGPU buffers are written to a copy of the range, which goes back.)
        if dst.is_segmented() && count > 0 {
            let word = if flags & VK_QUERY_RESULT_64_BIT != 0 { 8u64 } else { 4 };
            let last = (pool.words() as u64 + u64::from(flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT != 0)) * word;
            let len = stride * u64::from(count - 1) + last;
            let Some((proxy, at)) = self.segment_stand_in(dst, offset, len) else { return };
            self.copy_query_results(pool, first, count, &proxy, at, stride, flags);
            self.copy_buffer(&proxy, dst, &[VkBufferCopy { srcOffset: at, dstOffset: offset, size: len }]);
            return;
        }
        let Some(gpu) = dst.gpu() else { return };
        let wide = flags & VK_QUERY_RESULT_64_BIT != 0;
        let n = if wide { 8u64 } else { 4 };
        // The counts of the several passes of a query are added on the host, once the GPU has them.
        let summed = pool.is_summed(first, count);
        let resume = summed && self.flush_stream();
        // (An emulated timestamp whose work is not done yet is unavailable, unless the copy waits for the results.)
        let emulated_stamps = pool.kind == VK_QUERY_TYPE_TIMESTAMP && !pool.writes_gpu_timestamps();
        let words = pool.result_words_with(first, count, !emulated_stamps || flags & VK_QUERY_RESULT_WAIT_BIT != 0);
        let results: Vec<(u64, bool)> = words.iter().map(|(w, available)| (w[0], *available)).collect();
        if resume {
            self.resume_pass();
        }
        let count_words = pool.words() as u64;
        for (i, (value, available)) in results.iter().enumerate() {
            let at = offset + i as u64 * stride;
            let on_gpu = !summed && pool.counts_on_gpu(first + i as u32);
            if let (Some(res), true, true) = (pool.resolve, *available, on_gpu) {
                self.stream.command(Command::CopyBufferToBuffer {
                    src: res,
                    src_offset: pool.slot(first + i as u32, 0) as u64 * RESOLVE_STRIDE,
                    dst: gpu,
                    dst_offset: at,
                    size: n,
                });
            } else if pool.resolve.is_none() || (*available && !on_gpu) || (!*available && flags & VK_QUERY_RESULT_PARTIAL_BIT != 0) {
                // (A partial result of a query still running or not started: the count so far, which is 0 here.)
                let values = words.get(i).map_or_else(|| vec![*value], |w| w.0.clone());
                for (k, v) in values.iter().enumerate() {
                    let bytes = if wide { v.to_le_bytes().to_vec() } else { (*v as u32).to_le_bytes().to_vec() };
                    self.stream.upload_buffer(gpu, at + k as u64 * n, &bytes);
                }
            }
            if flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT != 0 {
                let flag = *available as u64;
                let bytes = if wide { flag.to_le_bytes().to_vec() } else { (flag as u32).to_le_bytes().to_vec() };
                self.stream.upload_buffer(gpu, at + count_words * n, &bytes);
            }
        }
        dst.mark_gpu_written();
    }

    // -----------------------------------------------------------------------------------------------------------
    // Image commands
    // -----------------------------------------------------------------------------------------------------------

    fn buffer_image_layout(img: &Image, r: &VkBufferImageCopy) -> BufferImage {
        let sub = r.imageSubresource;
        let info = img.info;
        let (bw, bh) = info.block_dim();
        let row_len = if r.bufferRowLength == 0 { r.imageExtent.width } else { r.bufferRowLength };
        let img_h = if r.bufferImageHeight == 0 { r.imageExtent.height } else { r.bufferImageHeight };
        let texel = info.aspect_bytes(sub.aspectMask) as u64;
        let layers = if sub.layerCount == VK_REMAINING_ARRAY_LAYERS { img.array_layers - sub.baseArrayLayer } else { sub.layerCount };
        let is_3d = img.image_type == VK_IMAGE_TYPE_3D;
        BufferImage {
            row_bytes: row_len.div_ceil(bw) as u64 * texel,
            rows: img_h.div_ceil(bh),
            width_bytes: r.imageExtent.width.div_ceil(bw) as u64 * texel,
            block_rows: r.imageExtent.height.div_ceil(bh),
            block_h: bh,
            slices: if is_3d { r.imageExtent.depth } else { layers },
            origin: Origin3d {
                x: r.imageOffset.x.max(0) as u32,
                y: r.imageOffset.y.max(0) as u32,
                z: if is_3d { r.imageOffset.z.max(0) as u32 } else { sub.baseArrayLayer },
            },
            size: Extent3d { width: r.imageExtent.width, height: r.imageExtent.height, depth_or_array_layers: if is_3d { r.imageExtent.depth } else { layers } },
            mip: sub.mipLevel,
            aspect: formats::aspect(sub.aspectMask),
        }
    }

    /// The one region that covers a linear image (it has a single mip level and layer).
    fn whole_linear(img: &Image) -> VkBufferImageCopy {
        VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 },
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: img.extent,
        }
    }

    /// A linear image is about to be read or partly written: its texture takes what the application wrote to the memory.
    fn linear_in(&mut self, img: &Arc<Image>) {
        for plane in &img.planes {
            self.linear_in(plane);
        }
        self.block_in(img);
        self.peer_in(img);
        self.slab_in(img);
        let Some(backing) = img.linear_backing() else { return };
        if backing.take_host_dirty() {
            self.stream.end_pass();
            let region = Self::whole_linear(img);
            self.copy_buffer_to_image(backing, img, &region);
        }
    }

    /// A linear image was written: its memory takes the texture's contents (and reaches the shadow when the GPU is waited for).
    fn linear_out(&mut self, img: &Arc<Image>) {
        for plane in &img.planes {
            self.linear_out(plane);
        }
        self.peer_out(img);
        self.block_out(img);
        self.slab_out(img);
        let Some(backing) = img.linear_backing() else { return };
        let region = Self::whole_linear(img);
        self.copy_image_to_buffer(img, backing, &region);
    }

    /// The copy between the slices of a 3D image that `slab` holds and the slab, from the image into the slab or back.
    fn slab_copy(image: &Image, link: crate::resource::SlabLink, to_image: bool) -> VkImageCopy {
        let (width, height, _) = image.mip_extent(link.mip);
        let color = |mip_level: u32, layers: u32| VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: mip_level, baseArrayLayer: 0, layerCount: layers };
        let (of_image, of_slab) = (color(link.mip, 1), color(0, if link.flat { link.count } else { 1 }));
        let (at, zero) = (VkOffset3D { x: 0, y: 0, z: link.first as i32 }, VkOffset3D { x: 0, y: 0, z: 0 });
        let extent = VkExtent3D { width, height, depth: link.count };
        if to_image {
            VkImageCopy { srcSubresource: of_slab, srcOffset: zero, dstSubresource: of_image, dstOffset: at, extent }
        } else {
            VkImageCopy { srcSubresource: of_image, srcOffset: at, dstSubresource: of_slab, dstOffset: zero, extent }
        }
    }

    /// A slab (see [`crate::resource::SliceViews`]) is about to be used: it takes the slices of its image.
    fn slab_in(&mut self, slab: &Arc<Image>) {
        let Some((image, link)) = slab.slab_link() else { return };
        // (A slab the open render pass renders to has the slices as the pass left them: its image takes them when the pass ends.)
        if self.alias_rp.iter().any(|a| Arc::ptr_eq(a, slab)) {
            return;
        }
        self.linear_in(&image);
        self.stream.end_pass();
        self.copy_image(&image, slab, &Self::slab_copy(&image, link, false));
    }

    /// A slab was written: its image takes the slices.
    fn slab_out(&mut self, slab: &Arc<Image>) {
        let Some((image, link)) = slab.slab_link() else { return };
        self.stream.end_pass();
        self.copy_image(slab, &image, &Self::slab_copy(&image, link, true));
        self.linear_out(&image);
    }

    /// `vkCmdCopyMemoryIndirectKHR`: the copies the records of the table say, in order (the table is read as the
    /// commands before this one left it).
    fn copy_memory_indirect(&mut self, table: &Arc<Buffer>, offset: u64, stride: u64, count: u32) {
        const RECORD: u64 = std::mem::size_of::<VkCopyMemoryIndirectCommandKHR>() as u64;
        let records = self.indirect_records(table, offset, stride, count, RECORD);
        for rec in &records {
            let word = |at: usize| u64::from_le_bytes(rec[at..at + 8].try_into().unwrap());
            let (src_address, dst_address, size) = (word(0), word(8), word(16));
            if size == 0 {
                continue;
            }
            let (Some((src, src_offset)), Some((dst, dst_offset))) = (self.resolve_range(src_address, size), self.resolve_range(dst_address, size)) else { continue };
            self.copy_buffer(&src, &dst, &[VkBufferCopy { srcOffset: src_offset, dstOffset: dst_offset, size }]);
        }
    }

    /// `vkCmdCopyMemoryToImageIndirectKHR`.
    fn copy_memory_to_image_indirect(&mut self, table: &Arc<Buffer>, offset: u64, stride: u64, count: u32, dst: &Arc<Image>, subresources: &[VkImageSubresourceLayers]) {
        const RECORD: u64 = std::mem::size_of::<VkCopyMemoryToImageIndirectCommandKHR>() as u64;
        let records = self.indirect_records(table, offset, stride, count, RECORD);
        self.linear_in(dst);
        for (i, rec) in records.iter().enumerate() {
            // SAFETY: a record is the plain data of the command structure, `RECORD` bytes.
            let c: VkCopyMemoryToImageIndirectCommandKHR = unsafe { std::ptr::read_unaligned(rec.as_ptr() as *const VkCopyMemoryToImageIndirectCommandKHR) };
            let Some((src, src_offset)) = self.resolve_range(c.srcAddress, 1) else { continue };
            let mut sub = subresources.get(i).copied().unwrap_or(c.imageSubresource);
            let (mut offset, mut extent) = (c.imageOffset, c.imageExtent);
            if dst.image_type == VK_IMAGE_TYPE_3D {
                (sub, offset, extent) = transfer::indirect_slices(sub, dst.mip_extent(sub.mipLevel).2, offset, extent);
            }
            let region = VkBufferImageCopy {
                bufferOffset: src_offset,
                bufferRowLength: c.bufferRowLength,
                bufferImageHeight: c.bufferImageHeight,
                imageSubresource: sub,
                imageOffset: offset,
                imageExtent: extent,
            };
            self.copy_buffer_to_image(&src, dst, &region);
        }
        self.linear_out(dst);
    }

    /// The `count` records of `size` bytes, `stride` apart from byte `offset` of `table`.
    fn indirect_records(&mut self, table: &Arc<Buffer>, offset: u64, stride: u64, count: u32, size: u64) -> Vec<Vec<u8>> {
        if count == 0 {
            return Vec::new();
        }
        let stride = if stride == 0 { size } else { stride };
        let bytes = self.buffer_contents(table, offset, stride * (u64::from(count) - 1) + size);
        (0..u64::from(count)).map(|i| bytes[(i * stride) as usize..(i * stride + size) as usize].to_vec()).collect()
    }

    /// The buffer holding the bytes `[address, address + len)` and the offset of `address` in it.
    fn resolve_range(&self, address: u64, len: u64) -> Option<(Arc<Buffer>, u64)> {
        self.dev.resolve_address(address, len).or_else(|| self.dev.resolve_address(address, 1))
    }

    fn copy_buffer_to_image(&mut self, src: &Arc<Buffer>, dst: &Arc<Image>, r: &VkBufferImageCopy) {
        if !dst.parts.is_empty() {
            for (part, region) in Self::buffer_regions_of_parts(dst, std::slice::from_ref(r)) {
                self.copy_buffer_to_image(src, &part, &region);
            }
            return;
        }
        if src.is_segmented() {
            return self.copy_segmented(src, dst, r, true);
        }
        if let Some((plane, block)) = dst.plane_target(r.imageSubresource.aspectMask) {
            let plane = plane.clone();
            self.copy_buffer_to_image(src, &plane, &crate::ycbcr::plane_buffer_region(r, block));
            return;
        }
        if dst.blocks.is_some() {
            self.copy_buffer_to_blocks(src, dst, r);
            return;
        }
        let (Some(sb), Some(tex)) = (src.binding(), dst.tex()) else { return };
        if let Some(plane) = transfer::partial_write_plane(dst, r) {
            transfer::write_plane_partial(self.dev, self.stream, dst, plane, r, sb.gpu);
            return;
        }
        if let Some(plane) = depthwrite::plane_of(dst, r.imageSubresource.aspectMask) {
            // The buffer's offset in its memory is the origin of the GPU buffer (host changes were uploaded).
            depthwrite::write_depth(self.dev, self.stream, dst, plane, r, sb.gpu);
            return;
        }
        if let Some(p) = packedwrite::layout_of(dst, r.imageSubresource.aspectMask) {
            packedwrite::write_packed(self.dev, self.stream, dst, p, r, sb.gpu);
            return;
        }
        let l = Self::buffer_image_layout(dst, r);
        let tcopy = TextureCopy { texture: tex, mip_level: l.mip, origin: l.origin, aspect: l.aspect };
        let image_pitch = l.row_bytes * l.rows as u64;
        // Through the CPU copy of host-visible memory: repack the rows to 256-byte pitch. (Not for a buffer the GPU wrote and
        // the CPU copy has not caught up with: an earlier copy of this submission into it is only on the GPU.)
        if sb.memory.is_host_visible() && !src.gpu_dirty.load(std::sync::atomic::Ordering::SeqCst) {
            let out_row = align_up(l.width_bytes, 256).max(256);
            let total = out_row as usize * l.block_rows as usize * l.slices as usize;
            let mut data = vec![0u8; total];
            let ok = sb.memory.with_shadow(sb.offset + r.bufferOffset, (image_pitch * l.slices as u64) as usize, |shadow| {
                for z in 0..l.slices as usize {
                    for row in 0..l.block_rows as usize {
                        let s = z * image_pitch as usize + row * l.row_bytes as usize;
                        let line = &shadow[s..s + l.width_bytes as usize];
                        let d = (z * l.block_rows as usize + row) * out_row as usize;
                        data[d..d + line.len()].copy_from_slice(line);
                    }
                }
            });
            // Never mapped: the buffer holds zeros.
            let _ = ok;
            self.stream.upload_texture(&data, out_row as u32, l.block_rows, tcopy, l.size);
            return;
        }
        let aligned = l.row_bytes % 256 == 0 || (l.block_rows <= 1 && l.slices <= 1);
        if aligned {
            self.stream.command(Command::CopyBufferToTexture {
                src: BufferCopy { buffer: sb.gpu, offset: sb.offset * 0 + r.bufferOffset, bytes_per_row: align_up(l.row_bytes, 256) as u32, rows_per_image: l.rows },
                dst: tcopy,
                size: l.size,
            });
            return;
        }
        // A stencil aspect is copied in whole, not a row at a time: from rows no copy can read as they are, the rows are put into
        // a scratch of the subresource, as the part of one is.
        if let Some(plane) = transfer::copied_plane(dst, r.imageSubresource.aspectMask) {
            transfer::write_plane_partial(self.dev, self.stream, dst, plane, r, sb.gpu);
            return;
        }
        // One block row at a time.
        for z in 0..l.slices {
            for row in 0..l.block_rows {
                let off = r.bufferOffset + z as u64 * image_pitch + row as u64 * l.row_bytes;
                let h = (l.size.height - row * l.block_h).min(l.block_h);
                self.stream.command(Command::CopyBufferToTexture {
                    src: BufferCopy { buffer: sb.gpu, offset: off, bytes_per_row: align_up(l.width_bytes, 256) as u32, rows_per_image: 1 },
                    dst: TextureCopy { origin: Origin3d { x: l.origin.x, y: l.origin.y + row * l.block_h, z: l.origin.z + z }, ..tcopy },
                    size: Extent3d { width: l.size.width, height: h, depth_or_array_layers: 1 },
                });
            }
        }
    }

    fn copy_image_to_buffer(&mut self, src: &Arc<Image>, dst: &Arc<Buffer>, r: &VkBufferImageCopy) {
        if !src.parts.is_empty() {
            for (part, region) in Self::buffer_regions_of_parts(src, std::slice::from_ref(r)) {
                self.copy_image_to_buffer(&part, dst, &region);
            }
            return;
        }
        if dst.is_segmented() {
            return self.copy_segmented(dst, src, r, false);
        }
        if let Some((plane, block)) = src.plane_target(r.imageSubresource.aspectMask) {
            let plane = plane.clone();
            self.copy_image_to_buffer(&plane, dst, &crate::ycbcr::plane_buffer_region(r, block));
            return;
        }
        if src.blocks.is_some() {
            self.copy_blocks_to_buffer(src, dst, r);
            return;
        }
        let (Some(db), Some(tex)) = (dst.gpu(), src.tex()) else { return };
        if let Some(plane) = transfer::plane_of(src, r.imageSubresource.aspectMask) {
            transfer::read_plane(self.dev, self.stream, src, plane, r, db);
            dst.mark_gpu_written();
            return;
        }
        if let Some(plane) = transfer::packed_plane_of(src, r.imageSubresource.aspectMask) {
            transfer::read_plane(self.dev, self.stream, src, plane, r, db);
            dst.mark_gpu_written();
            return;
        }
        let l = Self::buffer_image_layout(src, r);
        let tcopy = TextureCopy { texture: tex, mip_level: l.mip, origin: l.origin, aspect: l.aspect };
        let image_pitch = l.row_bytes * l.rows as u64;
        let aligned = l.row_bytes % 256 == 0 || (l.block_rows <= 1 && l.slices <= 1);
        if aligned {
            self.stream.command(Command::CopyTextureToBuffer {
                src: tcopy,
                dst: BufferCopy { buffer: db, offset: r.bufferOffset, bytes_per_row: align_up(l.row_bytes, 256) as u32, rows_per_image: l.rows },
                size: l.size,
            });
        } else {
            for z in 0..l.slices {
                for row in 0..l.block_rows {
                    let off = r.bufferOffset + z as u64 * image_pitch + row as u64 * l.row_bytes;
                    let h = (l.size.height - row * l.block_h).min(l.block_h);
                    self.stream.command(Command::CopyTextureToBuffer {
                        src: TextureCopy { origin: Origin3d { x: l.origin.x, y: l.origin.y + row * l.block_h, z: l.origin.z + z }, ..tcopy },
                        dst: BufferCopy { buffer: db, offset: off, bytes_per_row: align_up(l.width_bytes, 256) as u32, rows_per_image: 1 },
                        size: Extent3d { width: l.size.width, height: h, depth_or_array_layers: 1 },
                    });
                }
            }
        }
        dst.mark_range_written(r.bufferOffset, image_pitch * u64::from(l.slices));
    }

    fn copy_image(&mut self, src: &Arc<Image>, dst: &Arc<Image>, r: &VkImageCopy) {
        // A plane of a multi-planar image is an image of its own. The extent counts the texel blocks of the source, and a
        // block of either side is one texel of its plane.
        let planes = (src.plane_target(r.srcSubresource.aspectMask), dst.plane_target(r.dstSubresource.aspectMask));
        if (planes.0.is_some() || planes.1.is_some()) && !src.info.is_compressed() && !dst.info.is_compressed() {
            let side = |img: &Arc<Image>, plane: Option<(&Arc<Image>, (u32, u32))>| plane.map_or((img.clone(), (1, 1)), |(p, b)| (p.clone(), b));
            let ((s_img, sb), (d_img, db)) = (side(src, planes.0), side(dst, planes.1));
            let (s, d) = (r.srcSubresource, r.dstSubresource);
            let plane_of = |sub: VkImageSubresourceLayers, is_plane: bool| if is_plane { VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, ..sub } } else { sub };
            let blocks = VkImageCopy {
                srcSubresource: plane_of(s, planes.0.is_some()),
                srcOffset: VkOffset3D { x: r.srcOffset.x / sb.0 as i32, y: r.srcOffset.y / sb.1 as i32, z: r.srcOffset.z },
                dstSubresource: plane_of(d, planes.1.is_some()),
                dstOffset: VkOffset3D { x: r.dstOffset.x / db.0 as i32, y: r.dstOffset.y / db.1 as i32, z: r.dstOffset.z },
                extent: VkExtent3D { width: r.extent.width.div_ceil(sb.0), height: r.extent.height.div_ceil(sb.1), depth: r.extent.depth },
            };
            self.copy_image(&s_img, &d_img, &blocks);
            return;
        }
        if src.blocks.is_some() || dst.blocks.is_some() {
            self.copy_image_blocks(src, dst, r);
            return;
        }
        let (Some(st), Some(dt)) = (src.tex(), dst.tex()) else { return };
        if src.fold.is_folded() || dst.fold.is_folded() {
            self.copy_image_folded(src, dst, r, st, dt);
            return;
        }
        let (s, d) = (r.srcSubresource, r.dstSubresource);
        let src3 = src.image_type == VK_IMAGE_TYPE_3D;
        let dst3 = dst.image_type == VK_IMAGE_TYPE_3D;
        let layers = if s.layerCount == VK_REMAINING_ARRAY_LAYERS { src.array_layers - s.baseArrayLayer } else { s.layerCount };
        // (A multisampled image has a layer for each sample of each layer.)
        let depth = if src3 { r.extent.depth } else { layers * src.samples };
        // WebGPU copies inside one texture need disjoint subresources, and all the slices of a 3D texture's level are one
        // subresource: a copy inside one level (of a 3D image, or of overlapping layers) goes through a buffer, too.
        let layer_overlap = s.baseArrayLayer < d.baseArrayLayer + layers && d.baseArrayLayer < s.baseArrayLayer + layers;
        let same_subresource = Arc::ptr_eq(src, dst) && s.mipLevel == d.mipLevel && (src3 || dst3 || layer_overlap);
        // WebGPU copies all the aspects of a depth/stencil texture or none: one aspect of a combined format goes through a
        // buffer, too.
        let one_aspect = |img: &Image, mask: VkImageAspectFlags| img.info.is_depth_stencil() && mask != img.info.aspects();
        // ... and so does a part of a subresource of a depth/stencil texture, which a WebGPU copy cannot move either.
        let part = |img: &Image, mip: u32, offset: VkOffset3D| {
            let (w, h, _) = img.mip_extent(mip);
            img.info.is_depth_stencil() && (offset.x != 0 || offset.y != 0 || r.extent.width != w || r.extent.height != h)
        };
        // The depth and the stencil of a part move one after the other (a buffer holds the texels of one aspect).
        let both = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        if s.aspectMask == both && d.aspectMask == both && (part(src, s.mipLevel, r.srcOffset) || part(dst, d.mipLevel, r.dstOffset)) {
            for aspect in [VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT] {
                let one = VkImageCopy {
                    srcSubresource: VkImageSubresourceLayers { aspectMask: aspect, ..s },
                    dstSubresource: VkImageSubresourceLayers { aspectMask: aspect, ..d },
                    ..*r
                };
                self.copy_image(src, dst, &one);
            }
            return;
        }
        if src.info.gpu != dst.info.gpu
            || src.info.conv != dst.info.conv
            || same_subresource
            || one_aspect(src, s.aspectMask)
            || one_aspect(dst, d.aspectMask)
            || part(src, s.mipLevel, r.srcOffset)
            || part(dst, d.mipLevel, r.dstOffset)
        {
            // Formats of the same texel size copy through the bytes they hold: WebGPU copies need equal formats, but a
            // buffer holds the texels of any format. The packed formats go through their Vulkan byte layout, and so do the
            // depth and stencil aspects (VK_KHR_maintenance8 lets them copy to and from color images of the same texel size).
            let src_plane = transfer::plane_of(src, s.aspectMask);
            let dst_plane = transfer::plane_of(dst, d.aspectMask);
            let src_bytes = src_plane.map_or(src.info.texel_bytes, |p| p.bytes());
            let dst_bytes = dst_plane.map_or(dst.info.texel_bytes, |p| p.bytes());
            if src_bytes != dst_bytes || (src.info.is_depth_stencil() && src_plane.is_none()) || (dst.info.is_depth_stencil() && dst_plane.is_none()) {
                diag("vkCmdCopyImage between these formats is not supported");
                return;
            }
            let (sb, db) = (src.info.block_dim(), dst.info.block_dim());
            // The extent is in texels of the source; a texel block of either format is one unit of the copy.
            let (blocks_x, blocks_y) = (r.extent.width.div_ceil(sb.0), r.extent.height.div_ceil(sb.1));
            // A whole number of texels per row (texels of 3, 6 or 12 bytes) and a multiple of 256 bytes.
            let row_bytes = align_up(blocks_x as u64 * src_bytes as u64, formats::lcm(256, src_bytes as u64));
            let tmp = self.stream.temp_buffer(
                "vk copy image through a buffer",
                row_bytes * blocks_y as u64 * depth as u64,
                buffer_usage::COPY_SRC | buffer_usage::COPY_DST | buffer_usage::STORAGE,
            );
            let through = BufferCopy { buffer: tmp, offset: 0, bytes_per_row: row_bytes as u32, rows_per_image: blocks_y };
            // The same region as the layout of a buffer, for the transfers that are passes.
            let region = |sub: VkImageSubresourceLayers, offset: VkOffset3D| VkBufferImageCopy {
                bufferOffset: 0,
                bufferRowLength: (row_bytes / src_bytes as u64) as u32,
                bufferImageHeight: blocks_y,
                imageSubresource: sub,
                imageOffset: offset,
                imageExtent: VkExtent3D { width: r.extent.width, height: r.extent.height, depth: if src3 { r.extent.depth } else { 1 } },
            };
            if let Some(plane) = src_plane.or_else(|| transfer::packed_plane_of(src, s.aspectMask)) {
                transfer::read_plane(self.dev, self.stream, src, plane, &region(s, r.srcOffset), tmp);
            } else {
                let from = TextureCopy {
                    texture: st,
                    mip_level: s.mipLevel,
                    origin: Origin3d { x: r.srcOffset.x.max(0) as u32, y: r.srcOffset.y.max(0) as u32, z: if src3 { r.srcOffset.z.max(0) as u32 } else { s.baseArrayLayer * src.samples } },
                    aspect: formats::aspect(s.aspectMask),
                };
                self.stream.command(Command::CopyTextureToBuffer {
                    src: from,
                    dst: through,
                    size: Extent3d { width: blocks_x * sb.0, height: blocks_y * sb.1, depth_or_array_layers: depth },
                });
            }
            let mut w = region(d, r.dstOffset);
            w.imageExtent.depth = if dst3 { r.extent.depth } else { 1 };
            w.bufferRowLength = (row_bytes / dst_bytes as u64) as u32;
            if let Some(plane) = transfer::partial_write_plane(dst, &w) {
                transfer::write_plane_partial(self.dev, self.stream, dst, plane, &w, tmp);
            } else if let Some(plane) = depthwrite::plane_of(dst, d.aspectMask) {
                depthwrite::write_depth(self.dev, self.stream, dst, plane, &w, tmp);
            } else if let Some(p) = packedwrite::layout_of(dst, d.aspectMask) {
                packedwrite::write_packed(self.dev, self.stream, dst, p, &w, tmp);
            } else {
                let to = TextureCopy {
                    texture: dt,
                    mip_level: d.mipLevel,
                    origin: Origin3d { x: r.dstOffset.x.max(0) as u32, y: r.dstOffset.y.max(0) as u32, z: if dst3 { r.dstOffset.z.max(0) as u32 } else { d.baseArrayLayer * dst.samples } },
                    aspect: formats::aspect(d.aspectMask),
                };
                self.stream.command(Command::CopyBufferToTexture {
                    src: through,
                    dst: to,
                    size: Extent3d { width: blocks_x * db.0, height: blocks_y * db.1, depth_or_array_layers: depth },
                });
            }
            return;
        }
        self.stream.command(Command::CopyTextureToTexture {
            src: TextureCopy {
                texture: st,
                mip_level: s.mipLevel,
                origin: Origin3d { x: r.srcOffset.x.max(0) as u32, y: r.srcOffset.y.max(0) as u32, z: if src3 { r.srcOffset.z.max(0) as u32 } else { s.baseArrayLayer * src.samples } },
                aspect: formats::aspect(s.aspectMask),
            },
            dst: TextureCopy {
                texture: dt,
                mip_level: d.mipLevel,
                origin: Origin3d { x: r.dstOffset.x.max(0) as u32, y: r.dstOffset.y.max(0) as u32, z: if dst3 { r.dstOffset.z.max(0) as u32 } else { d.baseArrayLayer * dst.samples } },
                aspect: formats::aspect(d.aspectMask),
            },
            size: Extent3d { width: r.extent.width, height: r.extent.height, depth_or_array_layers: depth },
        });
    }

    /// `vkCmdCopyImage` between multisampled images of which one is folded ([`Image::fold`]): the samples of the layers that are in
    /// one block of both images move in one copy.
    fn copy_image_folded(&mut self, src: &Arc<Image>, dst: &Arc<Image>, r: &VkImageCopy, st: gpu::TextureId, dt: gpu::TextureId) {
        if src.samples != dst.samples || src.info.gpu != dst.info.gpu || Arc::ptr_eq(src, dst) {
            diag("vkCmdCopyImage of a folded multisampled image is made between two images of one format and sample count");
            return;
        }
        let (s, d) = (r.srcSubresource, r.dstSubresource);
        let layers = if s.layerCount == VK_REMAINING_ARRAY_LAYERS { src.array_layers - s.baseArrayLayer } else { s.layerCount };
        let mut done = 0;
        while done < layers {
            let (sl, dl) = (s.baseArrayLayer + done, d.baseArrayLayer + done);
            let run = (layers - done).min(src.block_run(sl)).min(dst.block_run(dl));
            let ((sx, sz), (dx, dz)) = (src.sample_at(sl, 0), dst.sample_at(dl, 0));
            self.stream.command(Command::CopyTextureToTexture {
                src: TextureCopy {
                    texture: st,
                    mip_level: 0,
                    origin: Origin3d { x: r.srcOffset.x.max(0) as u32 + sx, y: r.srcOffset.y.max(0) as u32, z: sz },
                    aspect: TextureAspect::All,
                },
                dst: TextureCopy {
                    texture: dt,
                    mip_level: 0,
                    origin: Origin3d { x: r.dstOffset.x.max(0) as u32 + dx, y: r.dstOffset.y.max(0) as u32, z: dz },
                    aspect: TextureAspect::All,
                },
                size: Extent3d { width: r.extent.width, height: r.extent.height, depth_or_array_layers: run * src.samples },
            });
            done += run;
        }
    }

    fn blit_image(&mut self, src: &Arc<Image>, dst: &Arc<Image>, r: &VkImageBlit, filter: VkFilter) {
        let sw = r.srcOffsets[1].x - r.srcOffsets[0].x;
        let sh = r.srcOffsets[1].y - r.srcOffsets[0].y;
        let dw = r.dstOffsets[1].x - r.dstOffsets[0].x;
        let dh = r.dstOffsets[1].y - r.dstOffsets[0].y;
        let sd = r.srcOffsets[1].z - r.srcOffsets[0].z;
        let dd = r.dstOffsets[1].z - r.dstOffsets[0].z;
        // A 1:1 blit is a copy (of texels: a compressed source's copy moves blocks, so it is sampled like any other blit).
        if sw > 0 && sh > 0 && sw == dw && sh == dh && sd == dd && crate::blit::is_texture_copy(&src.info, &dst.info) && !src.info.is_compressed() {
            let copy = VkImageCopy {
                srcSubresource: r.srcSubresource,
                srcOffset: r.srcOffsets[0],
                dstSubresource: r.dstSubresource,
                dstOffset: r.dstOffsets[0],
                extent: VkExtent3D { width: sw as u32, height: sh as u32, depth: sd.max(1) as u32 },
            };
            self.copy_image(src, dst, &copy);
            return;
        }
        crate::blit::blit(self.dev, self.stream, src, dst, r, filter);
    }

    fn resolve_image(&mut self, src: &Arc<Image>, dst: &Arc<Image>, r: &VkImageResolve, mode: &crate::command::ResolveMode) {
        let (Some(_), Some(_)) = (src.tex(), dst.tex()) else { return };
        // (`VK_KHR_maintenance10`: a depth or stencil aspect resolves into an image of another format that has it in the same
        // representation, a combined format into a single-aspect one or the other way round; it is drawn into the target, whatever
        // its format.)
        let ds = r.srcSubresource.aspectMask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        let aspects_ok = ds != 0
            && (ds & VK_IMAGE_ASPECT_DEPTH_BIT == 0 || src.info.gpu.has_depth() && dst.info.gpu.has_depth())
            && (ds & VK_IMAGE_ASPECT_STENCIL_BIT == 0 || src.info.gpu.has_stencil() && dst.info.gpu.has_stencil());
        if src.info.gpu != dst.info.gpu && !aspects_ok {
            diag("vkCmdResolveImage resolves images of the same format only");
            return;
        }
        let (sw, sh, _) = src.mip_extent(r.srcSubresource.mipLevel);
        let (dw, dh, _) = dst.mip_extent(r.dstSubresource.mipLevel);
        let (o, d) = (r.srcOffset, r.dstOffset);
        let (w, h) = (r.extent.width, r.extent.height);
        let in_range = o.x >= 0 && o.y >= 0 && d.x >= 0 && d.y >= 0 && o.x as u32 + w <= sw && o.y as u32 + h <= sh && d.x as u32 + w <= dw && d.y as u32 + h <= dh;
        if !in_range || w == 0 || h == 0 {
            return;
        }
        let layers = if r.srcSubresource.layerCount == VK_REMAINING_ARRAY_LAYERS { src.array_layers - r.srcSubresource.baseArrayLayer } else { r.srcSubresource.layerCount };
        // The slices of a 3D destination are its depth (WebGPU resolves into 2D views only, so they are resolved by draws).
        let dst_3d = dst.image_type == VK_IMAGE_TYPE_3D;
        let count = if dst_3d { r.extent.depth.max(1) } else { layers };
        let format = dst.info.gpu;
        // An sRGB format is averaged as the stored values through its linear sibling when the transfer function is skipped.
        let raw = (mode.flags & VK_RESOLVE_IMAGE_SKIP_TRANSFER_FUNCTION_BIT_KHR != 0).then(|| crate::resource::srgb_linear_sibling(format)).flatten();
        // (The source is read as the array of the layers of the samples of its layer.)
        let view = |img: &Arc<Image>, sub: &VkImageSubresourceLayers, layer: u32, aspect: TextureAspect| {
            let three = img.image_type == VK_IMAGE_TYPE_3D;
            let samples = img.samples > 1;
            img.gpu_view(gpu::TextureViewDesc {
                format: raw,
                dimension: Some(if three { gpu::ViewDimension::D3 } else if samples { gpu::ViewDimension::D2Array } else { gpu::ViewDimension::D2 }),
                aspect,
                base_mip_level: sub.mipLevel,
                mip_level_count: Some(1),
                base_array_layer: if three { 0 } else { img.sample_at(sub.baseArrayLayer + layer, 0).1 },
                array_layer_count: Some(img.samples),
            })
        };
        let aspects = r.srcSubresource.aspectMask;
        for i in 0..count {
            let (src_layer, dst_layer) = (if dst_3d { i.min(layers.saturating_sub(1)) } else { i }, if dst_3d { 0 } else { i });
            if aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) != 0 {
                // The target is an attachment (one mip level and layer, both aspects); the source is read through the view of one aspect.
                let one = |img: &Arc<Image>, sub: &VkImageSubresourceLayers, layer: u32, aspect: TextureAspect, samples: u32| {
                    img.gpu_view(gpu::TextureViewDesc {
                        format: None,
                        dimension: Some(if samples > 1 { gpu::ViewDimension::D2Array } else { gpu::ViewDimension::D2 }),
                        aspect,
                        base_mip_level: sub.mipLevel,
                        mip_level_count: Some(1),
                        base_array_layer: img.sample_layer(sub.baseArrayLayer + layer, 0),
                        array_layer_count: Some(samples),
                    })
                };
                let Some(dv) = one(dst, &r.dstSubresource, dst_layer, TextureAspect::All, 1) else { continue };
                self.stream.end_pass();
                let mk = |view| crate::resolve::DepthRegion {
                    src: view,
                    dst: dv,
                    format,
                    samples: src.samples,
                    src_at: (o.x, o.y),
                    dst_at: (d.x as u32, d.y as u32),
                    size: (w, h),
                };
                if aspects & VK_IMAGE_ASPECT_DEPTH_BIT != 0 && format.has_depth() {
                    if let Some(v) = one(src, &r.srcSubresource, src_layer, TextureAspect::DepthOnly, src.samples) {
                        crate::resolve::draw_depth(self.dev, self.stream, &mk(v), crate::resolve::Reduce::of(mode.depth).unwrap_or(crate::resolve::Reduce::Zero));
                    }
                }
                if aspects & VK_IMAGE_ASPECT_STENCIL_BIT != 0 && format.has_stencil() {
                    if let Some(v) = one(src, &r.srcSubresource, src_layer, TextureAspect::StencilOnly, src.samples) {
                        crate::resolve::draw_stencil(self.dev, self.stream, &mk(v), crate::resolve::Reduce::of(mode.stencil).unwrap_or(crate::resolve::Reduce::Zero));
                    }
                }
                continue;
            }
            let (Some(sv), Some(dv)) = (view(src, &r.srcSubresource, src_layer, TextureAspect::All), view(dst, &r.dstSubresource, dst_layer, TextureAspect::All)) else { continue };
            // (The samples of a layer of a folded image are in the columns of its block.)
            let src_dx = src.sample_at(r.srcSubresource.baseArrayLayer + src_layer, 0).0 as i32;
            self.stream.end_pass();
            let region = crate::resolve::Region {
                src: sv,
                dst: dv,
                format: raw.unwrap_or(format),
                samples: src.samples,
                src_at: (o.x + src_dx, o.y),
                dst_at: (d.x as u32, d.y as u32),
                size: (w, h),
                depth_slice: dst_3d.then(|| d.z.max(0) as u32 + i),
                zero: mode.color == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
            };
            crate::resolve::draw(self.dev, self.stream, &region);
        }
    }

    /// The mip level and texture layer of each subresource of `range` (a multisampled image has a layer for each sample).
    fn subresources(img: &Image, range: &VkImageSubresourceRange) -> Vec<(u32, u32)> {
        let mips = if range.levelCount == VK_REMAINING_MIP_LEVELS { img.mip_levels - range.baseMipLevel } else { range.levelCount };
        let layers = if range.layerCount == VK_REMAINING_ARRAY_LAYERS { img.array_layers - range.baseArrayLayer } else { range.layerCount };
        let mut out = Vec::new();
        for m in range.baseMipLevel..range.baseMipLevel + mips {
            for l in range.baseArrayLayer..range.baseArrayLayer + layers {
                out.extend((0..img.samples).map(|s| (m, img.sample_layer(l, s))));
            }
        }
        out
    }

    fn clear_color_image(&mut self, img: &Arc<Image>, color: &VkClearColorValue, ranges: &[VkImageSubresourceRange]) {
        let value = texture_clear(color, &img.info);
        if img.fold.is_folded() {
            self.clear_color_folded(img, value, ranges);
            return;
        }
        // A texture that cannot be a render target (the shared exponent format) is cleared by writing the texel everywhere.
        let writable = formats::optimal_features(&img.info, self.dev.physical.features) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT != 0;
        // (And the 8-bit signed normalized formats, which render targets are only on some adapters.)
        let texel = if writable { None } else { formats::ufloat_texel(img.info.gpu, value).map(|t| t.to_le_bytes().to_vec()).or_else(|| formats::snorm8_texel(img.info.gpu, value)) };
        for range in ranges {
            for (mip, layer) in Self::subresources(img, range) {
                let is_3d = img.image_type == VK_IMAGE_TYPE_3D;
                let depth = if is_3d { img.mip_extent(mip).2 } else { 1 };
                if let Some(texel) = &texel {
                    let Some(texture) = img.tex() else { continue };
                    let (w, h, _) = img.mip_extent(mip);
                    let row = (w * texel.len() as u32).next_multiple_of(256);
                    let words = texel.repeat(row as usize / texel.len() * (h * depth) as usize + 1);
                    let words = &words[..(row * h * depth) as usize];
                    let dst = TextureCopy { texture, mip_level: mip, origin: Origin3d { x: 0, y: 0, z: if is_3d { 0 } else { layer } }, aspect: TextureAspect::All };
                    self.stream.upload_texture(words, row, h, dst, Extent3d { width: w, height: h, depth_or_array_layers: depth });
                    continue;
                }
                for slice in 0..depth {
                    let view = img.gpu_view(gpu::TextureViewDesc {
                        format: None,
                        dimension: Some(if is_3d { gpu::ViewDimension::D3 } else { gpu::ViewDimension::D2 }),
                        aspect: TextureAspect::All,
                        base_mip_level: mip,
                        mip_level_count: Some(1),
                        base_array_layer: if is_3d { 0 } else { layer },
                        array_layer_count: Some(1),
                    });
                    let Some(view) = view else { continue };
                    self.stream.begin_render_pass(RenderPassDesc {
                        color: vec![Some(ColorAttachment {
                            view,
                            resolve_target: None,
                            depth_slice: is_3d.then_some(slice),
                            load: LoadOp::Clear(value),
                            store: true,
                        })],
                        depth_stencil: None,
                        occlusion_query_set: None,
                    });
                    self.stream.end_pass();
                }
                if is_3d {
                    // one pass per slice covers the whole mip level
                }
            }
        }
    }

    /// `vkCmdClearColorImage` of a folded multisampled image ([`Image::fold`]): the layer of the texture that holds a layer of every
    /// block is cleared by a pass when all of those layers of the image are cleared, else by rectangles drawn over the blocks
    /// whose layer is (see [`crate::clear`]).
    fn clear_color_folded(&mut self, img: &Arc<Image>, value: [f64; 4], ranges: &[VkImageSubresourceRange]) {
        let (per, blocks, samples) = (img.fold.per_block, img.fold.blocks, img.samples);
        let mut cleared = vec![false; img.array_layers as usize];
        for range in ranges {
            let layers = if range.layerCount == VK_REMAINING_ARRAY_LAYERS { img.array_layers - range.baseArrayLayer } else { range.layerCount };
            for layer in range.baseArrayLayer..(range.baseArrayLayer + layers).min(img.array_layers) {
                cleared[layer as usize] = true;
            }
        }
        let (w, h, _) = img.mip_extent(0);
        let key = crate::clear::ClearKey { colors: vec![Some((img.info.gpu, true))], depth_stencil: None, samples: 1 };
        let values = crate::clear::ClearValues { colors: vec![crate::clear::color_words(value, img.info.gpu.kind())], depth: 0.0, stencil: 0 };
        for local in 0..per {
            // (The blocks whose layer `local` is cleared; the layers a last block lacks are of no image.)
            let todo: Vec<u32> = (0..blocks).filter(|b| cleared.get((b * per + local) as usize) == Some(&true)).collect();
            let whole = todo.len() == (0..blocks).filter(|b| ((b * per + local) as usize) < cleared.len()).count();
            if todo.is_empty() {
                continue;
            }
            for sample in 0..samples {
                let view = img.gpu_view(gpu::TextureViewDesc {
                    format: None,
                    dimension: Some(gpu::ViewDimension::D2),
                    aspect: TextureAspect::All,
                    base_mip_level: 0,
                    mip_level_count: Some(1),
                    base_array_layer: img.sample_layer(local, sample),
                    array_layer_count: Some(1),
                });
                let Some(view) = view else { continue };
                self.stream.begin_render_pass(RenderPassDesc {
                    color: vec![Some(ColorAttachment { view, resolve_target: None, depth_slice: None, load: if whole { LoadOp::Clear(value) } else { LoadOp::Load }, store: true })],
                    depth_stencil: None,
                    occlusion_query_set: None,
                });
                if !whole {
                    let rects: Vec<VkRect2D> =
                        todo.iter().map(|&b| VkRect2D { offset: VkOffset2D { x: (b * w) as i32, y: 0 }, extent: VkExtent2D { width: w, height: h } }).collect();
                    crate::clear::clear_rects(self.dev, self.stream, &key, &values, &rects, (w * blocks, h));
                }
                self.stream.end_pass();
            }
        }
    }

    fn clear_depth_stencil_image(&mut self, img: &Arc<Image>, value: &VkClearDepthStencilValue, ranges: &[VkImageSubresourceRange]) {
        let g = img.info.gpu;
        let depth = self.stored_depth(img, value.depth, ranges.iter().any(|r| r.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT != 0));
        // (The value of one level, staged once for all its layers.)
        let mut staged: Option<(u32, BufferId, u64)> = None;
        for range in ranges {
            let clear_depth = range.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT != 0;
            let clear_stencil = range.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT != 0;
            for (mip, layer) in Self::subresources(img, range) {
                // A stencil-only texture is cleared by copying the value in: on Dawn over lavapipe, the layers of a multisampled
                // stencil image cleared by a pass each were read back (by the next submission's partial copy) with rows of the texels
                // from before the clear, and a copy of the value in does not show it.
                if clear_stencil && !g.has_depth() {
                    let (Some(texture), (w, h, _)) = (img.tex(), img.mip_extent(mip)) else { continue };
                    self.copy_stencil_value(texture, mip, layer, (w, h), value.stencil as u8, &mut staged);
                    continue;
                }
                let Some(view) = img.gpu_view(gpu::TextureViewDesc {
                    format: None,
                    dimension: Some(gpu::ViewDimension::D2),
                    aspect: TextureAspect::All,
                    base_mip_level: mip,
                    mip_level_count: Some(1),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                }) else {
                    continue;
                };
                self.stream.begin_render_pass(RenderPassDesc {
                    color: Vec::new(),
                    depth_stencil: Some(DepthStencilAttachment {
                        view,
                        depth: g.has_depth().then(|| (if clear_depth { LoadOp::Clear(depth) } else { LoadOp::Load }, true)),
                        stencil: g.has_stencil().then(|| (if clear_stencil { LoadOp::Clear(value.stencil) } else { LoadOp::Load }, true)),
                        depth_read_only: false,
                        stencil_read_only: false,
                    }),
                    occlusion_query_set: None,
                });
                self.stream.end_pass();
            }
        }
    }

    /// Writes `value` to every texel of the stencil-only subresource (`mip`, `layer`) of `texture`, which is `w` by `h` texels, by
    /// copying it in. `staged`: the value of one level, staged once for all its layers.
    fn copy_stencil_value(&mut self, texture: gpu::TextureId, mip: u32, layer: u32, (w, h): (u32, u32), value: u8, staged: &mut Option<(u32, BufferId, u64)>) {
        let row = w.next_multiple_of(256);
        let (buffer, offset) = match staged.filter(|s| s.0 == mip) {
            Some((_, b, o)) => (b, o),
            None => {
                let (b, o) = self.stream.stage(&vec![value; (row * h) as usize], 256);
                *staged = Some((mip, b, o));
                (b, o)
            }
        };
        self.stream.command(Command::CopyBufferToTexture {
            src: BufferCopy { buffer, offset, bytes_per_row: row, rows_per_image: h },
            dst: TextureCopy { texture, mip_level: mip, origin: Origin3d { x: 0, y: 0, z: layer }, aspect: TextureAspect::StencilOnly },
            size: Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        });
    }

    /// Writes zeros to every texel of the stencil-only images bound to memory since the commands last ran, by copies, before any command
    /// names them. A new `Stencil8` texture does not begin on Dawn over a GPU as WebGPU says it does, from zeros: the first pass that
    /// loaded (or cleared) it began from the texels the memory held before, in aligned blocks (see [`Exec::clear_stencil_by_copy`]), so
    /// that a pass that adds to the stencil, or draws over a part of it, ended with the values of an earlier image. A copy over every
    /// texel leaves nothing of the memory to start from.
    fn zero_fresh_stencil(&mut self) {
        // (The commands of a secondary buffer run inside the render pass: the images wait for the next run of a submission's own.)
        if self.rp.is_some() {
            return;
        }
        for img in self.dev.take_fresh_stencil() {
            let Some(tex) = img.tex() else { continue };
            self.stream.end_pass();
            for mip in 0..img.mip_levels {
                let (w, h, _) = img.mip_extent(mip);
                let w = w * img.fold.blocks;
                let row = w.next_multiple_of(256);
                // A copy into a depth/stencil texture covers the whole subresource (WebGPU), so each level is one copy per layer, from the
                // device's buffer of zeros (kept: a large image does not stage its zeros at every submission).
                let Some(zeros) = self.dev.zero_source(u64::from(row) * u64::from(h)).and_then(|b| b.gpu()) else { continue };
                for z in 0..img.texture_layers() {
                    self.stream.command(Command::CopyBufferToTexture {
                        src: BufferCopy { buffer: zeros, offset: 0, bytes_per_row: row, rows_per_image: h },
                        dst: TextureCopy { texture: tex, mip_level: mip, origin: Origin3d { x: 0, y: 0, z }, aspect: TextureAspect::StencilOnly },
                        size: Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                    });
                }
            }
        }
    }

    /// The clear that the pass `desc` begins with, of a stencil-only attachment, made as [`Exec::clear_depth_stencil_image`] makes
    /// it: the value is copied into the texture, and the pass loads it. On Dawn over lavapipe the clear of the first pass that
    /// rendered to a Stencil8 texture left aligned blocks of texels (four wide, four rows high or more) as the memory held them
    /// before, so that the draws over them started from what an earlier texture had left there. The clears of later passes, and a
    /// copy into the texture before the first pass, did not.
    ///
    /// A native multisample subpass (see [`crate::native_ms`]) is left to clear its own attachment: its views are the 4-sample
    /// stand-ins, which WebGPU cannot copy into (a multisampled texture is no copy destination, and the stand-in's usage has no
    /// copy bit); a texel the pass does not clear is moved in from the sample layers by `native_ms::upload`, as for any load.
    fn clear_stencil_by_copy(&mut self, desc: &mut RenderPassDesc) {
        if self.native_active() {
            return;
        }
        let Some(ds) = desc.depth_stencil.as_mut() else { return };
        let (None, Some((LoadOp::Clear(value), store))) = (ds.depth, ds.stencil) else { return };
        let Some(a) = self.rp.as_ref() else { return };
        let Some(v) = a.rp.subpasses.get(a.subpass).and_then(|sp| sp.depth).and_then(|r| r.used()).and_then(|idx| a.views.get(idx)) else { return };
        let layer = a.layer.min(v.layer_count.saturating_sub(1));
        let sample = a.sample.min(v.image.samples.saturating_sub(1));
        let Some((texture, mip, z)) = v.attachment_subresource(layer, sample) else { return };
        let (w, h, _) = v.target().mip_extent(mip);
        ds.stencil = Some((LoadOp::Load, store));
        self.copy_stencil_value(texture, mip, z, (w, h), value as u8, &mut None);
    }

    /// The clears of `vkCmdClearAttachments` that a pass restart cannot do (they cover a part of the attachments, or
    /// the pass has drawn already): a draw per rectangle (see [`crate::clear`]).
    fn clear_attachment_rects(&mut self, attachments: &[VkClearAttachment], rects: &[VkClearRect]) {
        let target = self.target_size();
        let Some(a) = self.rp.as_ref() else { return };
        let sp = &a.rp.subpasses[a.subpass];
        let mut key = crate::clear::ClearKey { colors: Vec::new(), depth_stencil: None, samples: 1 };
        let mut values = crate::clear::ClearValues { colors: Vec::new(), depth: 0.0, stencil: 0 };
        let mut any = false;
        // The targets of the pass are laid out by fragment output location (as `subpass_desc` has them): an attachment
        // with no location is not in the pass.
        let nslots = (0..sp.colors.len()).filter_map(|i| crate::pipeline::Targets::slot_in(&a.locations, i)).map(|s| s + 1).max().unwrap_or(0);
        // (The pass has the targets of its group.)
        let nslots = nslots.saturating_sub(a.group as usize * crate::pipeline::target_width(self.dev)).min(crate::pipeline::target_width(self.dev));
        key.colors = vec![None; nslots];
        values.colors = vec![[0; 4]; nslots];
        for (i, r) in sp.colors.iter().enumerate() {
            let (Some(idx), Some(slot)) = (r.used(), crate::pipeline::Targets::slot_in(&a.locations, i)) else { continue };
            let Some(slot) = self.group_target(slot) else { continue };
            let att = &a.rp.attachments[idx];
            let cleared = attachments.iter().find(|ca| ca.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT != 0 && ca.colorAttachment as usize == i);
            any |= cleared.is_some();
            key.colors[slot] = Some((att.info.gpu, cleared.is_some()));
            // SAFETY: a color clear holds a color.
            values.colors[slot] = cleared.map_or([0; 4], |ca| {
                let words = crate::clear::color_words(format_clear(unsafe { &ca.clearValue.color }, &att.info), att.info.gpu.kind());
                // (A target that keeps alpha alone takes red, where the draw of the clear writes it.)
                if att.info.is_alpha_only() { [words[3], 0, 0, 0] } else { words }
            });
        }
        if let Some(idx) = sp.depth.and_then(|r| r.used()) {
            let att = &a.rp.attachments[idx];
            let g = att.info.gpu;
            let depth = attachments.iter().find(|ca| ca.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT != 0 && g.has_depth());
            let stencil = attachments.iter().find(|ca| ca.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT != 0 && g.has_stencil());
            // SAFETY: a depth/stencil clear holds a depth/stencil value.
            unsafe {
                if let Some(d) = depth {
                    values.depth = d.clearValue.depthStencil.depth;
                }
                if let Some(s) = stencil {
                    values.stencil = s.clearValue.depthStencil.stencil;
                }
            }
            any |= depth.is_some() || stencil.is_some();
            key.depth_stencil = Some((g, depth.is_some(), stencil.is_some()));
        }
        if !any {
            return;
        }
        // (The count attachment of an exact occlusion query is in the pass: the clear's pipeline has it, and writes nothing there.)
        if let Some(k) = self.open_count_slot() {
            if key.colors.len() <= k {
                key.colors.resize(k + 1, None);
                values.colors.resize(k + 1, [0; 4]);
            }
            key.colors[k] = Some((crate::exact_count::COUNT_FORMAT, false));
        }
        let rects: Vec<VkRect2D> = rects.iter().map(|r| r.rect).collect();
        // A clear is no draw: the samples of its quads count in no occlusion query (the draws after it count in a new slot).
        if self.stream.occlusion_open() {
            self.stream.pass_command(Command::EndOcclusionQuery);
        }
        crate::clear::clear_rects(self.dev, self.stream, &key, &values, &rects, target);
        self.restart_span();
        // The pass state (pipeline, viewport, scissor, bind groups) is the clear's now.
        self.applied = Applied::default();
    }

    /// `vkCmdClearAttachments` inside a render pass: each layer of the framebuffer the rectangles cover is cleared in the
    /// pass that renders to it.
    fn clear_attachments(&mut self, attachments: &[VkClearAttachment], rects: &[VkClearRect]) {
        let attachments = &self.range_attachment_clears(attachments)[..];
        // (With multiview the rectangles clear every view of the subpass.)
        let multiview = self.subpass_views().is_some();
        let samples = self.subpass_samples();
        let groups = self.subpass_groups();
        for &group in &groups {
            // The pass of a group clears the color attachments of its targets; the first group's clears the depth and the stencil.
            let in_group = |ca: &VkClearAttachment| {
                if ca.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT == 0 {
                    return group == groups[0];
                }
                self.rp.as_ref().and_then(|a| crate::pipeline::Targets::slot_in(&a.locations, ca.colorAttachment as usize)).is_some_and(|slot| slot / crate::pipeline::target_width(self.dev) == group as usize)
            };
            let attachments: Vec<VkClearAttachment> = attachments.iter().filter(|ca| in_group(ca)).copied().collect();
            if attachments.is_empty() {
                continue;
            }
            for layer in self.subpass_layers() {
                let here: Vec<VkClearRect> = rects.iter().filter(|r| multiview || (layer >= r.baseArrayLayer && layer - r.baseArrayLayer < r.layerCount)).cloned().collect();
                if here.is_empty() {
                    continue;
                }
                for sample in 0..samples {
                    self.set_target(layer, sample, group);
                    self.clear_attachments_in_layer(&attachments, &here);
                }
            }
        }
    }

    /// The clear of one layer. WebGPU cannot clear in the middle of a pass: when the rectangle covers the whole
    /// attachment and nothing was drawn yet the pass restarts with clear load ops.
    fn clear_attachments_in_layer(&mut self, attachments: &[VkClearAttachment], rects: &[VkClearRect]) {
        let (tw, th) = self.target_size();
        let full = rects.iter().all(|r| r.rect.offset.x <= 0 && r.rect.offset.y <= 0 && r.rect.extent.width >= tw && r.rect.extent.height >= th);
        // (Under conditional rendering the clear is drawn: a load op cannot be predicated.)
        if !full || self.stream.gate_armed().is_some() {
            self.clear_attachment_rects(attachments, rects);
            return;
        }
        let Some(a) = self.rp.as_ref() else { return };
        let Some(mut desc) = self.subpass_desc(&[]) else { return };
        let sp = &a.rp.subpasses[a.subpass];
        for ca in attachments {
            if ca.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT != 0 {
                let idx = ca.colorAttachment as usize;
                let target = crate::pipeline::Targets::slot_in(&a.locations, idx).and_then(|slot| self.group_target(slot)).unwrap_or(usize::MAX);
                if let (Some(Some(c)), Some(r)) = (desc.color.get_mut(target), sp.colors.get(idx).and_then(|r| r.used())) {
                    // SAFETY: a color clear holds a color.
                    c.load = LoadOp::Clear(texture_clear(unsafe { &ca.clearValue.color }, &a.rp.attachments[r].info));
                }
            }
            if let Some(ds) = desc.depth_stencil.as_mut() {
                // SAFETY: a depth/stencil clear holds a depth/stencil value.
                let v = unsafe { ca.clearValue.depthStencil };
                if ca.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT != 0 {
                    ds.depth = ds.depth.map(|(_, s)| (LoadOp::Clear(v.depth), s));
                }
                if ca.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT != 0 {
                    ds.stencil = ds.stencil.map(|(_, s)| (LoadOp::Clear(v.stencil), s));
                }
            }
        }
        // Everything not cleared keeps its contents.
        let cleared_targets: Vec<usize> = attachments
            .iter()
            .filter(|ca| ca.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT != 0)
            .filter_map(|ca| crate::pipeline::Targets::slot_in(&a.locations, ca.colorAttachment as usize).and_then(|slot| self.group_target(slot)))
            .collect();
        for (i, c) in desc.color.iter_mut().enumerate() {
            if let (Some(c), false) = (c.as_mut(), cleared_targets.contains(&i)) {
                c.load = LoadOp::Load;
            }
        }
        if let Some(ds) = desc.depth_stencil.as_mut() {
            if !attachments.iter().any(|ca| ca.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT != 0) {
                ds.depth = ds.depth.map(|(_, s)| (LoadOp::Load, s));
            }
            if !attachments.iter().any(|ca| ca.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT != 0) {
                ds.stencil = ds.stencil.map(|(_, s)| (LoadOp::Load, s));
            }
        }
        let counts = self.rp.as_ref().is_some_and(|a| a.group == self.subpass_groups()[0]);
        desc.occlusion_query_set = self.pass_query_set.filter(|_| counts);
        self.clear_stencil_by_copy(&mut desc);
        self.add_count_attachment(&mut desc);
        let start = self.stream.begin_render_pass(desc);
        if start == PassStart::Started {
            self.epilogue.clear();
        }
        // (A pass the clear merged into ended the count of its query slot: the draws after the clear count in a new one.)
        if start == PassStart::Started || !self.stream.occlusion_open() {
            self.restart_span();
        }
        self.applied = Applied::default();
    }
}

/// The commands conditional rendering affects (VK_EXT_conditional_rendering): draws, dispatches and attachment clears.
fn conditional_affects(c: &Cmd) -> bool {
    matches!(
        c,
        Cmd::Draw { .. }
            | Cmd::DrawIndexed { .. }
            | Cmd::DrawIndirect { .. }
            | Cmd::DrawIndexedIndirect { .. }
            | Cmd::DrawIndirectCount { .. }
            | Cmd::DrawByteCount { .. }
            | Cmd::DrawMeshTasks { .. }
            | Cmd::DrawMeshTasksIndirect { .. }
            | Cmd::DrawMeshTasksIndirectCount { .. }
            | Cmd::Dispatch { .. }
            | Cmd::DispatchIndirect { .. }
            | Cmd::ClearAttachments { .. }
    )
}

/// A buffer ↔ image copy region, resolved.
struct BufferImage {
    /// Bytes between two block rows in the buffer.
    row_bytes: u64,
    /// Block rows between two images in the buffer.
    rows: u32,
    /// Bytes of the copied part of a block row.
    width_bytes: u64,
    block_rows: u32,
    block_h: u32,
    /// Images (array layers or 3D slices) copied.
    slices: u32,
    origin: Origin3d,
    size: Extent3d,
    mip: u32,
    aspect: TextureAspect,
}

fn is_dynamic(ty: VkDescriptorType) -> bool {
    matches!(ty, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
}

#[allow(dead_code)]
fn _unused(_: TextureFormat) {}

/// The kind of `c` in [`times::KINDS`].
fn command_kind(c: &Cmd) -> usize {
    match c {
        Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::DrawIndirect { .. } | Cmd::DrawIndexedIndirect { .. } | Cmd::DrawIndirectCount { .. }
        | Cmd::DrawMeshTasks { .. } | Cmd::DrawMeshTasksIndirect { .. } | Cmd::DrawMeshTasksIndirectCount { .. } | Cmd::DrawByteCount { .. } => 0,
        Cmd::BindPipeline(_) | Cmd::BindShaders { .. } => 1,
        Cmd::BindDescriptorSets { .. } => 2,
        Cmd::PushConstants { .. } => 3,
        Cmd::BindVertexBuffers { .. } | Cmd::BindIndexBuffer { .. } => 4,
        Cmd::BeginRenderPass { .. } | Cmd::NextSubpass | Cmd::EndRenderPass => 5,
        Cmd::SetViewport { .. } | Cmd::SetScissor { .. } | Cmd::Dyn(..) => 6,
        Cmd::Dispatch { .. } | Cmd::DispatchIndirect { .. } => 7,
        Cmd::CopyBuffer { .. } | Cmd::CopyImage { .. } | Cmd::CopyBufferToImage { .. } | Cmd::CopyImageToBuffer { .. } | Cmd::BlitImage { .. }
        | Cmd::FillBuffer { .. } | Cmd::UpdateBuffer { .. } | Cmd::ClearColorImage { .. } | Cmd::ClearDepthStencilImage { .. } => 8,
        Cmd::Barrier | Cmd::BeginQuery { .. } | Cmd::EndQuery { .. } | Cmd::ResetQueryPool { .. } | Cmd::WriteTimestamp { .. } => 9,
        _ => 10,
    }
}

/// A draw a draw was cut into (`Exec::draw_cut`): `count` vertices or indices from `at` (relative to the draw's first), `instances`
/// from `done` (relative to its first instance), its primitives numbered from `prim` (relative to the draw's); or, with `list`, the
/// run of the list the draw is made of.
#[derive(Clone, Copy, Debug)]
struct Piece {
    at: u32,
    count: u32,
    done: u32,
    instances: u32,
    prim: u32,
    list: Option<RestartList>,
    /// The primitives `(k0, k1)` of the list the GPU works out (`Exec::gpu_list`).
    gpu: Option<(u32, u32)>,
}

/// The runs `(first, count)` of whole primitives of a draw of `count` vertices of the shape `(per, advance, multiple)` (see
/// `Exec::cut_shape`), each of at most `room` vertices where it can be (a run has at least `multiple` primitives).
fn shape_pieces((per, advance, multiple): (u32, u32, u32), count: u32, room: u32) -> Vec<(u32, u32)> {
    if count < per {
        return Vec::new();
    }
    let primitives = (count - per) / advance + 1;
    let run = ((room.saturating_sub(per) / advance + 1) / multiple * multiple).max(multiple);
    (0..primitives).step_by(run as usize).map(|p| (p * advance, (run.min(primitives - p) - 1) * advance + per)).collect()
}

#[cfg(test)]
mod cut_tests {
    use super::shape_pieces;

    #[test]
    fn a_list_is_cut_into_runs_of_whole_primitives() {
        assert_eq!(shape_pieces((3, 3, 1), 20, 7), vec![(0, 6), (6, 6), (12, 6)]);
        assert_eq!(shape_pieces((1, 1, 1), 5, 2), vec![(0, 2), (2, 2), (4, 1)]);
        assert_eq!(shape_pieces((4, 4, 1), 12, 100), vec![(0, 12)]);
        assert_eq!(shape_pieces((3, 3, 1), 2, 100), vec![]);
    }

    #[test]
    fn the_runs_of_a_strip_overlap_and_keep_the_winding() {
        // (Triangles 0..6 of a strip of 8 vertices: runs of 2, each starting on an even triangle.)
        assert_eq!(shape_pieces((3, 1, 2), 8, 5), vec![(0, 4), (2, 4), (4, 4)]);
        assert_eq!(shape_pieces((2, 1, 1), 5, 3), vec![(0, 3), (2, 3)]);
        // (A run holds at least the multiple, even where the room is less.)
        assert_eq!(shape_pieces((6, 2, 2), 12, 1), vec![(0, 8), (4, 8)]);
        let pieces = shape_pieces((6, 2, 2), 12, 1);
        // Every triangle (6 vertices from 2t) is in exactly one run.
        let mut seen = Vec::new();
        for (at, n) in pieces {
            assert_eq!(at % 4, 0);
            seen.extend((0..=(n - 6) / 2).map(|t| at / 2 + t));
        }
        assert_eq!(seen, vec![0, 1, 2, 3]);
    }

    /// The runs of a list a draw is made of: `(the list's indices of the run, the number of its first primitive)`.
    fn list_runs(list: &[u32], per: u32, room: u32) -> Vec<(Vec<u32>, u32)> {
        shape_pieces((per, per, 1), list.len() as u32, room).into_iter().map(|(at, n)| (list[at as usize..(at + n) as usize].to_vec(), at / per)).collect()
    }

    #[test]
    fn a_fan_is_cut_into_runs_that_repeat_its_hub() {
        use crate::restart::as_list;
        use vk_types::*;
        // (Six triangles of a fan of eight vertices, the first vertex provoking: (i + 1, i + 2, 0), as the fan draws them.)
        let indices: Vec<u32> = (0..8).collect();
        let list = as_list(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, &indices, None, true, 1).unwrap();
        let runs = list_runs(&list, 3, 7);
        assert_eq!(runs.len(), 3);
        for (k, (run, prim)) in runs.iter().enumerate() {
            assert_eq!(*prim, 2 * k as u32, "the primitives of a run are numbered on from the runs before it");
            for (t, tri) in run.chunks(3).enumerate() {
                let i = *prim + t as u32;
                assert_eq!(tri, [i + 1, i + 2, 0], "each triangle keeps its vertices, its order and the hub");
            }
        }
        assert_eq!(runs.iter().flat_map(|r| r.0.clone()).collect::<Vec<_>>(), list);
    }

    #[test]
    fn a_strip_that_restarts_is_cut_into_runs_numbered_across_the_restart() {
        use crate::restart::{as_list, restart_index};
        use vk_types::*;
        let r = restart_index(2);
        let indices = [0, 1, 2, 3, r, 4, 5, 6, 7];
        let list = as_list(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, &indices, Some(r), true, 1).unwrap();
        let runs = list_runs(&list, 3, 3);
        // (A primitive's number counts on across the restart: the first triangle after it is the third of the draw.)
        let prims: Vec<u32> = runs.iter().map(|r| r.1).collect();
        assert_eq!(prims, [0, 1, 2, 3]);
        assert_eq!(runs[2].0, [4, 5, 6]);
        // (The odd triangles keep their winding, their first vertex leading.)
        assert_eq!(runs[1].0, [1, 3, 2]);
        assert_eq!(runs[3].0, [5, 7, 6]);
    }

    #[test]
    fn the_runs_of_a_list_number_their_primitives_from_the_draws() {
        // (Patches of four control points, two to a run: the runs start at patches 0, 2, 4.)
        let list: Vec<u32> = (0..20).collect();
        let runs = list_runs(&list, 4, 8);
        assert_eq!(runs.iter().map(|r| r.1).collect::<Vec<_>>(), [0, 2, 4]);
        assert_eq!(runs[2].0, [16, 17, 18, 19]);
    }
}
