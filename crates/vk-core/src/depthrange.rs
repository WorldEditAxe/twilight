//! `VK_EXT_depth_range_unrestricted`: float depth beyond 0 to 1.
//!
//! WebGPU's depth is limited to 0 to 1 everywhere (clear values, viewport depth ranges, the hardware's depth), and
//! Vulkan's, with the extension, is not: a viewport may name any depth range, a float depth image may be cleared to any
//! value, and the depths drawn into it are what the viewport transform makes of them. A float depth image that holds such
//! depths is *ranged*: it stores `(depth - lo) / width` for the [`Range`] it was given (a power of two as wide, so that the
//! division is exact, from the lowest depth it has had to hold), a monotonic map, so the depth tests and the depth write need
//! no change, and the viewport the draws are given is the viewport's range mapped the same way. What reads or writes the
//! stored value itself (a clear, a copy to and from a buffer, the depth bounds test, a fragment shader's depth) maps it. An
//! image becomes ranged when a clear value or a draw's viewport needs it ([`crate::exec`]), and its range is widened when a
//! later one needs more; a command that reads it any other way (a sample, a blit, a resolve) makes it not ranged again first:
//! its depths are limited to 0 to 1 then, as the other formats' are. (A shader that reads the depth as a float, without comparing it,
//! reads a copy of the depths themselves instead, and the image keeps its range: see [`ImageView::depths`].)

use std::sync::Arc;

use gpu::shader_stage;
use gpu::{
    texture_usage, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindingResource, BindingType, Command,
    CommandStream, ComputePipelineDesc, Extent3d, Origin3d, PipelineLayoutId, ProgrammableStage, Resource, SampleType, ShaderModuleDesc,
    ShaderModuleId, StorageTextureAccess, TextureAspect, TextureCopy, TextureDesc, TextureDimension, TextureFormat, TextureViewDesc,
    TextureViewId, ViewDimension,
};

use crate::device::Device;
use crate::resolve::{DepthRegion, Reduce};
use crate::resource::{Image, ImageView};

/// The depths below and above which a [`Range`] is not made to reach (a viewport can name a depth of any size).
const LIMIT: f32 = 1e30;

/// The depths a ranged image holds: from `lo`, `width` far. (The floats' bits, so that a range can be a key.)
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Range {
    lo: u32,
    width: u32,
}

impl Range {
    /// The range of an image that is to hold the depths `low` to `high`, and 0 to 1.
    pub fn covering(low: f32, high: f32) -> Range {
        let lo = low.clamp(-LIMIT, 0.0);
        let span = high.clamp(1.0, LIMIT) - lo;
        let mut width = 1.0f32;
        while width < span {
            width *= 2.0;
        }
        Range { lo: lo.to_bits(), width: width.to_bits() }
    }

    /// The lowest depth the range holds.
    pub fn lo(self) -> f32 {
        f32::from_bits(self.lo)
    }

    /// The size of the range.
    pub fn width(self) -> f32 {
        f32::from_bits(self.width)
    }

    /// The highest depth the range holds.
    pub fn hi(self) -> f32 {
        self.lo() + self.width()
    }

    /// Whether the depths `low` to `high` are in the range.
    pub fn covers(self, low: f32, high: f32) -> bool {
        low >= self.lo() && high <= self.hi()
    }

    /// The range that holds what this one does and the depths `low` to `high`.
    pub fn widened(self, low: f32, high: f32) -> Range {
        Range::covering(low.min(self.lo()), high.max(self.hi()))
    }

    /// The stored value of the depth `d`.
    pub fn store(self, d: f32) -> f32 {
        (d - self.lo()) / self.width()
    }

    /// The depth the stored value `s` is.
    pub fn load(self, s: f32) -> f32 {
        s * self.width() + self.lo()
    }

    /// WGSL for the stored value of the depth that `e` is.
    pub fn store_wgsl(self, e: &str) -> String {
        format!("(({e}) - {:?}) / {:?}", self.lo(), self.width())
    }

    /// WGSL for the depth that the stored value `e` is.
    pub fn load_wgsl(self, e: &str) -> String {
        format!("(({e}) * {:?} + {:?})", self.width(), self.lo())
    }

    /// The range as the word an image holds it in (`0` is no range: a width is never 0).
    pub fn to_bits(self) -> u64 {
        (self.lo as u64) << 32 | self.width as u64
    }

    pub fn from_bits(bits: u64) -> Option<Range> {
        (bits != 0).then(|| Range { lo: (bits >> 32) as u32, width: bits as u32 })
    }
}

/// How far a copy of data of no known depths reaches into a float depth image (a buffer the GPU wrote, a color image): it may hold
/// the depths 0 to this, which a range from 0 stores exactly (the stored value is the depth over a power of two).
pub const UNKNOWN_REACH: f32 = 16_777_216.0;

/// The least a constant depth bias moves the depth by for a depth image to be ranged for it: less is rounding at the ends of 0 to 1,
/// which a program cannot tell from the clamp, and ranging for it would take half the precision of the depth of every shadow pass
/// of a program that enables the extension.
pub const BIAS_MIN_REACH: f32 = 1.0 / 1024.0;

/// How far a constant depth bias of `count` moves the depths of a draw that are at most `extent` in size: `count` steps of a float
/// depth (`2^(e-23)`, `e` the exponent of the largest depth) when `step`, or `count` itself (a bias in units of depth). A clamp
/// (0: none) limits it; the slope's part is not counted. 0 for less than [`BIAS_MIN_REACH`].
pub fn bias_reach(count: f32, step: bool, clamp: f32, extent: f32) -> f32 {
    let mut reach = count.abs();
    if step {
        reach *= 2f32.powi(extent.max(f32::MIN_POSITIVE).log2().floor() as i32 - 23);
    }
    if clamp != 0.0 {
        reach = reach.min(clamp.abs());
    }
    if reach >= BIAS_MIN_REACH {
        reach
    } else {
        0.0
    }
}

/// Whether `d` is a depth a plain depth image cannot hold.
pub fn outside(d: f32) -> bool {
    !(0.0..=1.0).contains(&d)
}

/// The words of the fragment stage's map of the viewport range `min` to `max` (`vk_shader::DEPTH_MAPPED`), for a draw that is clipped and
/// not clamped into an attachment that holds 0 to 1 only: the first depth, the size, by which the depth `z` the hardware interpolates
/// (in 0 to 1 where it is not clipped) is `min + z * size`, and the factor from a depth of the viewport to `z` (a bias is added in
/// the viewport's depth: 0 for a range of no size).
pub fn fragment_map(min: f32, max: f32) -> (f32, f32, f32) {
    let size = max - min;
    (min, size, if size != 0.0 { 1.0 / size } else { 0.0 })
}

/// Whether the depth of `img` can be ranged: only a float depth has the precision to be mapped.
pub fn can_range(img: &Image) -> bool {
    matches!(img.info.gpu, TextureFormat::Depth32Float | TextureFormat::Depth32FloatStencil8) && img.image_type != vk_types::VK_IMAGE_TYPE_3D
}

/// Stores the depth of `img`, in every level and layer, in the range `to` (not ranged: as a plain image does, limited to 0 to
/// 1) instead of in `from`: each is copied, and drawn back through the maps. Ends the open pass.
pub fn convert(dev: &Arc<Device>, stream: &mut CommandStream, img: &Arc<Image>, from: Option<Range>, to: Option<Range>) {
    let Some(tex) = img.tex() else { return };
    stream.end_pass();
    let format = img.info.gpu;
    let layers = img.array_layers * img.samples;
    let reduce = Reduce::Remap { from, to };
    for mip in 0..img.mip_levels {
        let (w, h, _) = img.mip_extent(mip);
        let size = Extent3d { width: w, height: h, depth_or_array_layers: layers };
        let copy = dev.adapter.create_texture(&TextureDesc {
            label: "vk depth range copy",
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format,
            usage: texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING,
            view_formats: Vec::new(),
        });
        let at = |texture, mip_level| TextureCopy { texture, mip_level, origin: Origin3d { x: 0, y: 0, z: 0 }, aspect: TextureAspect::All };
        stream.command(Command::CopyTextureToTexture { src: at(tex, mip), dst: at(copy, 0), size });
        for layer in 0..layers {
            let src = dev.adapter.create_texture_view(
                copy,
                &TextureViewDesc {
                    format: None,
                    dimension: Some(ViewDimension::D2Array),
                    aspect: TextureAspect::DepthOnly,
                    base_mip_level: 0,
                    mip_level_count: Some(1),
                    base_array_layer: layer,
                    array_layer_count: Some(1),
                },
            );
            stream.release_after_submit(Resource::TextureView(src));
            let dst = img.gpu_view(TextureViewDesc {
                format: None,
                dimension: Some(ViewDimension::D2),
                aspect: TextureAspect::All,
                base_mip_level: mip,
                mip_level_count: Some(1),
                base_array_layer: layer,
                array_layer_count: Some(1),
            });
            let Some(dst) = dst else { continue };
            let region = DepthRegion { src, dst, format, samples: 1, src_at: (0, 0), dst_at: (0, 0), size: (w, h) };
            crate::resolve::draw_depth(dev, stream, &region, reduce);
        }
        stream.release_after_submit(Resource::Texture(copy));
    }
}

/// The compute shader that loads the stored depths of a ranged image and stores the depths they are, as floats (a plain depth texture
/// cannot hold a depth beyond 0 to 1: nothing WebGPU has can write one).
fn depths_wgsl(range: Range) -> String {
    format!(
        "@group(0) @binding(0) var src: texture_depth_2d_array;
@group(0) @binding(1) var dst: texture_storage_2d_array<r32float, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let d = textureDimensions(src);
    if (id.x >= d.x || id.y >= d.y) {{ return; }}
    textureStore(dst, vec2<i32>(id.xy), i32(id.z), vec4<f32>({}, 0.0f, 0.0f, 1.0f));
}}
",
        range.load_wgsl("textureLoad(src, vec2<i32>(id.xy), i32(id.z), 0)")
    )
}

impl ImageView {
    /// Whether [`ImageView::depths`] can make the copy for a binding of this view: a view of the depth of a ranged float image of one
    /// sample, as a 2D image or an array of them.
    pub fn has_depths(&self) -> bool {
        let img = self.target();
        img.is_ranged() && img.samples == 1 && self.planes.is_empty() && self.info.gpu.has_depth() && matches!(self.sampled_dimension(), ViewDimension::D2 | ViewDimension::D2Array)
    }

    /// A texture of the depths the view of a ranged float depth image holds (its levels and layers), as the red of an `R32Float`
    /// texture: a shader that reads a depth as a float reads it from a view of the copy, where the depth image itself would give the
    /// values it stores, which are not the depths (see [`Range`]). The copy is made by a compute pass recorded on `stream` (outside a
    /// pass) and released after the submission.
    pub fn depths(&self, stream: &mut CommandStream) -> Option<TextureViewId> {
        let img = self.target();
        let range = img.range().filter(|_| self.has_depths())?;
        img.tex()?;
        let dev = &img.dev;
        let a = &dev.adapter;
        let (w, h, _) = img.mip_extent(self.base_mip);
        let layers = self.layer_count;
        let tex = a.create_texture(&TextureDesc {
            label: "vk range depths",
            size: Extent3d { width: w, height: h, depth_or_array_layers: layers },
            mip_level_count: self.mip_count,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R32Float,
            usage: texture_usage::STORAGE_BINDING | texture_usage::TEXTURE_BINDING,
            view_formats: Vec::new(),
        });
        let module = dev.cache.shader_module(a, &ShaderModuleDesc { label: "vk range depths".into(), wgsl: depths_wgsl(range) });
        let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty };
        let bgl = dev.cache.bind_group_layout(
            a,
            &BindGroupLayoutDesc {
                entries: vec![
                    entry(0, BindingType::Texture { sample_type: SampleType::Depth, view_dimension: ViewDimension::D2Array, multisampled: false }),
                    entry(
                        1,
                        BindingType::StorageTexture { access: StorageTextureAccess::WriteOnly, format: TextureFormat::R32Float, view_dimension: ViewDimension::D2Array },
                    ),
                ],
            },
        );
        let layout = dev.cache.pipeline_layout(a, std::slice::from_ref(&bgl));
        let desc = ComputePipelineDesc {
            label: "vk range depths".into(),
            layout: PipelineLayoutId(0),
            compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() },
        };
        let pipeline = dev.cache.compute_pipeline(a, &desc, &layout, &module);
        for m in 0..self.mip_count {
            let (mw, mh) = ((w >> m).max(1), (h >> m).max(1));
            let Some(src) = img.gpu_view(TextureViewDesc {
                format: None,
                dimension: Some(ViewDimension::D2Array),
                aspect: TextureAspect::DepthOnly,
                base_mip_level: self.base_mip + m,
                mip_level_count: Some(1),
                base_array_layer: self.base_layer,
                array_layer_count: Some(layers),
            }) else {
                continue;
            };
            let dst = a.create_texture_view(
                tex,
                &TextureViewDesc {
                    format: None,
                    dimension: Some(ViewDimension::D2Array),
                    aspect: TextureAspect::All,
                    base_mip_level: m,
                    mip_level_count: Some(1),
                    base_array_layer: 0,
                    array_layer_count: Some(layers),
                },
            );
            let group = a.create_bind_group(&BindGroupDesc {
                layout: bgl.id(),
                entries: vec![
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(src) },
                    BindGroupEntry { binding: 1, resource: BindingResource::TextureView(dst) },
                ],
            });
            stream.release_after_submit(Resource::BindGroup(group));
            stream.release_after_submit(Resource::TextureView(dst));
            stream.begin_compute_pass();
            stream.pass_command(Command::SetComputePipeline(pipeline.id()));
            stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
            stream.pass_command(Command::Dispatch { x: mw.div_ceil(8), y: mh.div_ceil(8), z: layers });
            stream.end_pass();
        }
        let view = a.create_texture_view(
            tex,
            &TextureViewDesc {
                format: None,
                dimension: Some(self.sampled_dimension()),
                aspect: TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: Some(self.mip_count),
                base_array_layer: 0,
                array_layer_count: Some(layers),
            },
        );
        stream.release_after_submit(Resource::TextureView(view));
        stream.release_after_submit(Resource::Texture(tex));
        Some(view)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_map_is_inverted_by_load_and_keeps_the_order() {
        for r in [Range::covering(-7.0, 3.0), Range::covering(-1.5, 1.0), Range::covering(0.0, 1.4), Range::covering(-31.0, 31.0)] {
            for d in [r.lo(), -7.0f32, -3.0, 0.0, 0.25, 1.0, 2.0, 6.0, r.hi()] {
                if r.covers(d, d) {
                    assert!((r.load(r.store(d)) - d).abs() < 1e-5, "{d}");
                }
            }
            assert!(r.store(r.lo()) == 0.0 && r.store(r.hi()) == 1.0);
            assert!(r.store(-0.5) < r.store(0.0) && r.store(0.0) < r.store(0.25) && r.store(0.25) < r.store(0.75));
        }
    }

    #[test]
    fn a_range_is_as_wide_as_a_power_of_two_and_reaches_the_lowest_depth() {
        let r = Range::covering(-1.5, 1.0);
        assert_eq!((r.lo(), r.width(), r.hi()), (-1.5, 4.0, 2.5));
        let r = Range::covering(0.0, 1.5);
        assert_eq!((r.lo(), r.width()), (0.0, 2.0));
        // 0 to 1 are always held, whatever is asked for.
        let r = Range::covering(0.25, 0.5);
        assert_eq!((r.lo(), r.width()), (0.0, 1.0));
    }

    #[test]
    fn a_bias_reaches_by_its_steps_at_the_largest_depth() {
        // (The conformance suite's bias of 2^24 steps at the depth 0.9 is one: the step there is 2^-24.)
        assert_eq!(bias_reach(16_777_216.0, true, 0.0, 0.9), 1.0);
        assert_eq!(bias_reach(-16_777_216.0, true, 0.0, 1.0), 2.0);
        assert_eq!(bias_reach(16_777_216.0, true, 0.5, 0.9), 0.5);
        assert_eq!(bias_reach(3.0, false, 0.0, 0.9), 3.0);
        // A bias of a few steps is rounding at the ends.
        assert_eq!(bias_reach(4.0, true, 0.0, 1.0), 0.0);
        assert_eq!(bias_reach(0.0, true, 0.0, 1.0), 0.0);
    }

    #[test]
    fn a_depth_at_the_bound_of_a_range_is_stored_exactly() {
        // (The depth tests of the conformance suite compare the clamp bounds to 1.2e-7: the ones at the low end of a range, where the
        // division by the width is exact, and a range from 0 are stored without a rounding.)
        let r = Range::covering(-1.5, 1.0);
        for d in [-1.4f32, -1.5] {
            assert_eq!(r.load(r.store(d)), d);
        }
        let r = Range::covering(0.0, 1.5);
        for d in [1.4f32, 0.1, 1.5] {
            assert_eq!(r.load(r.store(d)), d);
        }
    }

    #[test]
    fn a_range_widens_to_hold_what_it_held_and_what_is_asked() {
        let r = Range::covering(-1.5, 1.0);
        assert!(r.covers(-1.5, 2.5) && !r.covers(-1.6, 1.0) && !r.covers(0.0, 2.6));
        let w = r.widened(-3.0, 1.0);
        assert!(w.covers(-3.0, 2.5));
        assert_eq!(r.widened(-1.4, 1.0), r);
    }

    #[test]
    fn a_range_is_a_word_and_no_range_is_zero() {
        let r = Range::covering(-3.0, 6.0);
        assert_eq!(Range::from_bits(r.to_bits()), Some(r));
        assert_eq!(Range::from_bits(Range::covering(0.0, 1.0).to_bits()).map(|r| r.width()), Some(1.0));
        assert_eq!(Range::from_bits(0), None);
    }

    #[test]
    fn depths_outside_zero_to_one_are_the_ones_a_plain_image_cannot_hold() {
        assert!(!outside(0.0) && !outside(1.0) && !outside(0.5));
        assert!(outside(-0.001) && outside(1.001) && outside(-7.0));
    }

    #[test]
    fn the_fragment_map_of_an_inverted_range_beyond_zero_to_one_runs_backwards_across_the_clip_volume() {
        // The range of the conformance suite's inverted depth range test: depth 0 of the clip volume is 1.85, depth 1 is -0.85.
        let (first, size, to_z) = fragment_map(1.85, -0.85);
        assert_eq!(first, 1.85);
        assert!((size + 2.7).abs() < 1e-6);
        assert!((first - 1.85).abs() < 1e-6 && (first + size + 0.85).abs() < 1e-6);
        // Half way through the volume the depth is the middle of the range, which the hardware would have kept at 0.5.
        assert!((first + 0.5 * size - 0.5).abs() < 1e-6);
        assert!((to_z * size - 1.0).abs() < 1e-6);
        // A range of no size maps every depth to its one value, and a bias has no depth to be scaled to.
        assert_eq!(fragment_map(2.0, 2.0), (2.0, 0.0, 0.0));
    }

    #[test]
    fn the_copy_of_the_depths_loads_them_through_the_range() {
        let wgsl = depths_wgsl(Range::covering(0.0, UNKNOWN_REACH));
        assert!(wgsl.contains("((textureLoad(src, vec2<i32>(id.xy), i32(id.z), 0)) * 16777216.0 + 0.0)"), "{wgsl}");
    }

    #[test]
    fn the_wgsl_maps_match_the_functions() {
        let r = Range::covering(-1.5, 1.0);
        assert_eq!(r.store_wgsl("v"), "((v) - -1.5) / 4.0");
        assert_eq!(r.load_wgsl("v"), "((v) * 4.0 + -1.5)");
    }
}
