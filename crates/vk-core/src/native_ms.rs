//! Natively multisampled subpasses.
//!
//! A multisampled image is a single-sampled array texture with a layer for each sample (`Image::sample_layer`), and a subpass that
//! renders to it is drawn once for each sample (`Exec::draw_once_stages`). WebGPU renders to multisampled textures of 4 samples
//! itself: a subpass whose attachments are all 4-sample images that nothing but the attachments and the transfers use, and whose
//! pipelines leave everything per sample to the rasterizer (no sample shading, sample builtins, coverage tricks or reads of the
//! attachments), is drawn once per draw into a 4-sample texture of the image's own, its *stand-in* ([`stand_in`]): an image of one
//! sample in the emulation's books (the draws see a single-sampled subpass) whose texture is a WebGPU texture of 4 samples. The
//! pipelines draw it with `multisample.count` 4 and the draw's sample mask (`VariantKey::native_ms`).
//!
//! Vulkan's rasterization of a multisampled draw without sample shading is WebGPU's: each pixel's coverage is the samples the primitive
//! covers at the standard locations (WebGPU's 4-sample pattern is the standard Vulkan one: (0.375, 0.125), (0.875, 0.375),
//! (0.125, 0.625), (0.625, 0.875)), the fragment shader runs once for the pixel (Vulkan allows once per sample too, which the layered
//! emulation does) and its outputs, the depth and stencil tests go to the covered samples.
//!
//! The image's texels are then in one of two places, [`Fresh`] says which is newer: the stand-in after a native subpass, the sample
//! layers after anything else wrote them. Whatever reads the image (a transfer, a subpass drawn sample by sample) first brings the
//! layers up to date ([`download`]: a draw per sample reads the sample out of the stand-in), and a native subpass that loads the
//! attachment first brings the stand-in up to date ([`upload`]: a draw shaded per sample writes each sample from its layer). The
//! depth goes by `frag_depth`, the stencil (which a shader cannot write) by one draw per bit through the bit's write mask. An image
//! whose subpasses are all native, and that is only resolved, never moves its texels: `vkCmdResolveImage` from a stand-in is a
//! WebGPU resolve of it ([`resolve`]).
//!
//! `VK_TWILIGHT_NATIVE_MS=0` turns it off.

use std::collections::HashMap;
use std::sync::Arc;

use gpu::shader_stage;
use gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutRef, BindingResource, BindingType, ColorAttachment,
    ColorTargetState, Command, CommandStream, CompareFunction, DepthStencilAttachment, DepthStencilState, FormatKind, LoadOp, ModuleRef,
    MultisampleState, PipelineLayoutId, ProgrammableStage, RenderPassDesc, RenderPipelineDesc, RenderPipelineRef, Resource, SampleType,
    ShaderModuleDesc, ShaderModuleId, StencilFaceState, StencilOperation, TextureAspect, TextureFormat, TextureViewDesc, TextureViewId,
    ViewDimension,
};
use vk_types::*;

use crate::device::Device;
use crate::resource::Image;
use crate::util::lock;

/// The sample count of WebGPU's multisampled textures (the only one besides 1).
pub const SAMPLES: u32 = 4;

/// Whether natively multisampled subpasses are on (`VK_TWILIGHT_NATIVE_MS=0`: off).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VK_TWILIGHT_NATIVE_MS").is_none_or(|v| v != "0"))
}

/// Where the newer texels of an image with a stand-in are.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Fresh {
    /// The stand-in and the sample layers hold the same texels (or neither holds any yet).
    #[default]
    Same,
    /// The stand-in: a native subpass rendered to it since.
    StandIn,
    /// The sample layers: something else wrote them since.
    Layers,
}

/// The native multisampling state of an image (`Image::native`).
#[derive(Default)]
pub struct NativeMs {
    pub stand_in: Option<Arc<Image>>,
    pub fresh: Fresh,
}

/// The color formats WebGPU multisamples without a feature (and whose texels survive a load and a store as they are).
fn color_format_ok(f: TextureFormat) -> bool {
    use TextureFormat::*;
    matches!(
        f,
        R8Unorm | R8Uint | R8Sint | Rg8Unorm | Rg8Uint | Rg8Sint | Rgba8Unorm | Rgba8UnormSrgb | Rgba8Uint | Rgba8Sint | Bgra8Unorm | Bgra8UnormSrgb
            | R16Uint | R16Sint | R16Float | Rg16Uint | Rg16Sint | Rg16Float | Rgba16Uint | Rgba16Sint | Rgba16Float | Rgb10a2Unorm | Rgb10a2Uint
    )
}

fn depth_format_ok(f: TextureFormat) -> bool {
    use TextureFormat::*;
    matches!(f, Depth16Unorm | Depth24Plus | Depth24PlusStencil8 | Depth32Float | Depth32FloatStencil8 | Stencil8)
}

/// Whether `img` can have a stand-in: a 2D image of 4 samples, one layer and one level, in a format WebGPU multisamples, that only
/// attachments and transfers use (a shader that samples or stores it would read the layers), with no other image or memory that holds
/// its texels (aliases, peers, linear or sparse memory, host transfers).
pub fn image_ok(img: &Image) -> Result<(), &'static str> {
    if img.samples != SAMPLES || img.image_type != VK_IMAGE_TYPE_2D || img.array_layers != 1 || img.mip_levels != 1 || img.fold.is_folded() {
        return Err("image: not one 2D layer and level of 4 samples");
    }
    if img.usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_HOST_TRANSFER_BIT) != 0 {
        return Err("image: sampled, storage, input attachment or host transfer usage");
    }
    let format_ok = if img.info.is_depth_stencil() { depth_format_ok(img.info.gpu) } else { color_format_ok(img.info.gpu) };
    if !format_ok || img.info.conv != crate::formats::Conv::Direct || img.info.is_scaled() || img.blocks.is_some() || !img.planes.is_empty() {
        return Err("image: format");
    }
    if img.linear || img.external || img.is_sparse() || img.flags & (VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0 || img.peer_group().is_some() || img.has_aliases() {
        return Err("image: linear, external, sparse, aliased or mutable");
    }
    if img.is_ranged() || img.tex().is_none() {
        return Err("image: ranged depth or no memory");
    }
    Ok(())
}

/// The stand-in of `img` (made on first use; see the module).
pub fn stand_in(img: &Arc<Image>) -> Option<Arc<Image>> {
    let mut n = lock(&img.native);
    if let Some(s) = &n.stand_in {
        return Some(s.clone());
    }
    let s = img.make_native_stand_in()?;
    n.stand_in = Some(s.clone());
    // (A new stand-in holds nothing: the image's texels are the layers'.)
    n.fresh = Fresh::Layers;
    Some(s)
}

/// Where the newer texels of `img` are (`Same` for an image without a stand-in).
pub fn fresh(img: &Image) -> Fresh {
    if img.samples != SAMPLES {
        return Fresh::Same;
    }
    let n = lock(&img.native);
    if n.stand_in.is_none() { Fresh::Same } else { n.fresh }
}

pub fn set_fresh(img: &Image, f: Fresh) {
    let mut n = lock(&img.native);
    if n.stand_in.is_some() {
        n.fresh = f;
    }
}

/// Whether the fragment shader `info` (of the SPIR-V `words`) leaves everything per sample to the rasterizer: no `SampleId`,
/// `SamplePosition` or `SampleMask` builtin in or out, no exported stencil reference, no input attachment (the emulation reads them
/// from the sample layers), no `InterpolateAtSample` / `InterpolateAtOffset` / `InterpolateAtCentroid` (the emulation evaluates them
/// from the sample of the layer).
pub fn fragment_sample_free(info: &vk_shader::ShaderInfo, words: &[u32]) -> bool {
    let sample_builtin = |b: &String| matches!(b.as_str(), "gl_SampleID" | "gl_SamplePosition" | "gl_SampleMaskIn" | "gl_SampleMask" | "gl_FragStencilRefARB");
    if info.builtins_in.iter().any(sample_builtin) || info.builtins_out.iter().any(sample_builtin) {
        return false;
    }
    if info.interlock || info.post_depth_coverage || !info.tile.reads.is_empty() || info.resources.iter().any(|r| matches!(r.kind, vk_shader::ResourceKind::InputAttachment { .. })) {
        return false;
    }
    !uses_interpolate_at(words)
}

/// Whether the SPIR-V module has an `OpExtInst` of `GLSL.std.450`'s `InterpolateAtCentroid` (76), `InterpolateAtSample` (77) or
/// `InterpolateAtOffset` (78) (of any instruction set: a false match only keeps the pipeline on the layers).
fn uses_interpolate_at(words: &[u32]) -> bool {
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        if count == 0 {
            return true;
        }
        if words[at] & 0xFFFF == 12 && count >= 5 && at + 4 < words.len() && (76..=78).contains(&words[at + 4]) {
            return true;
        }
        at += count;
    }
    false
}

// ---- conversions ----

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Part {
    Color,
    Depth,
    /// The stencil bit (the draw writes it where the source has it set; the stencil was cleared to 0).
    StencilBit(u32),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key {
    /// Into the stand-in (from the layers), else out of it into the layer of `sample`.
    upload: bool,
    /// The format of the texture (the attachment); the source is viewed in the same one.
    format: TextureFormat,
    part: Part,
    sample: u32,
}

struct Pipe {
    pipeline: RenderPipelineRef,
    bgl: BindGroupLayoutRef,
}

#[derive(Default)]
pub struct Cache {
    pipes: HashMap<Key, Arc<Pipe>>,
    modules: HashMap<Key, ModuleRef>,
}

fn wgsl(k: &Key) -> String {
    let color_ty = match k.format.kind() {
        FormatKind::Sint => "i32",
        FormatKind::Uint => "u32",
        _ => "f32",
    };
    let src = match (k.upload, k.part) {
        (true, Part::Color) => format!("texture_2d_array<{color_ty}>"),
        (true, Part::Depth) => "texture_depth_2d_array".to_string(),
        (true, Part::StencilBit(_)) => "texture_2d_array<u32>".to_string(),
        (false, Part::Color) => format!("texture_multisampled_2d<{color_ty}>"),
        (false, Part::Depth) => "texture_depth_multisampled_2d".to_string(),
        (false, Part::StencilBit(_)) => "texture_multisampled_2d<u32>".to_string(),
    };
    // (Into the stand-in the shader runs for each sample, the one `sample_index` names, and reads it from its layer.)
    let (args, load) = if k.upload {
        (", @builtin(sample_index) si: u32", "textureLoad(src, c, i32(si), 0)".to_string())
    } else {
        ("", format!("textureLoad(src, c, {})", k.sample))
    };
    let (ret, body) = match k.part {
        Part::Color => (format!(" -> @location(0) vec4<{color_ty}>"), format!("    return {load};")),
        Part::Depth => (" -> @builtin(frag_depth) f32".to_string(), format!("    return {load};")),
        Part::StencilBit(bit) => (String::new(), format!("    if ((({load}.x) >> {bit}u) & 1u) == 0u {{ discard; }}")),
    };
    format!(
        "@group(0) @binding(0) var src: {src};
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {{
    var v = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(v[i], 0.0, 1.0);
}}
@fragment fn fs(@builtin(position) pos: vec4<f32>{args}){ret} {{
    let c = vec2<i32>(pos.xy);
{body}
}}
"
    )
}

fn pipe_for(dev: &Device, k: Key) -> Arc<Pipe> {
    let mut c = lock(&dev.native_ms);
    if let Some(p) = c.pipes.get(&k) {
        return p.clone();
    }
    let module = c.modules.entry(k).or_insert_with(|| dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk native multisample copy".into(), wgsl: wgsl(&k) })).clone();
    let sample_type = match k.part {
        Part::Color => match k.format.kind() {
            FormatKind::Sint => SampleType::Sint,
            FormatKind::Uint => SampleType::Uint,
            _ => SampleType::UnfilterableFloat,
        },
        Part::Depth => SampleType::Depth,
        Part::StencilBit(_) => SampleType::Uint,
    };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: shader_stage::FRAGMENT,
                ty: BindingType::Texture { sample_type, view_dimension: if k.upload { ViewDimension::D2Array } else { ViewDimension::D2 }, multisampled: !k.upload },
            }],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let (targets, depth_stencil) = match k.part {
        Part::Color => (vec![Some(ColorTargetState { format: k.format, blend: None, write_mask: 0xF })], None),
        part => {
            let bit = match part {
                Part::StencilBit(b) => Some(b),
                _ => None,
            };
            let face = match bit {
                Some(_) => StencilFaceState { compare: CompareFunction::Always, fail_op: StencilOperation::Keep, depth_fail_op: StencilOperation::Keep, pass_op: StencilOperation::Replace },
                None => StencilFaceState::default(),
            };
            let ds = DepthStencilState {
                format: k.format,
                depth_write_enabled: bit.is_none(),
                depth_compare: CompareFunction::Always,
                stencil_front: face,
                stencil_back: face,
                stencil_read_mask: 0xFF,
                stencil_write_mask: bit.map_or(0, |b| 1 << b),
                depth_bias: 0,
                depth_bias_slope_scale: 0.0,
                depth_bias_clamp: 0.0,
            };
            (Vec::new(), Some(ds))
        }
    };
    let desc = RenderPipelineDesc {
        label: "vk native multisample copy pipeline".into(),
        layout: PipelineLayoutId(0),
        vertex: ProgrammableStage { module: ShaderModuleId(0), entry_point: "vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module: ShaderModuleId(0), entry_point: "fs".into() }),
        targets,
        primitive: Default::default(),
        depth_stencil,
        multisample: MultisampleState { count: if k.upload { SAMPLES } else { 1 }, mask: !0, alpha_to_coverage_enabled: false },
    };
    let pipeline = dev.cache.render_pipeline(&dev.adapter, &desc, &layout, &module, Some(&module));
    let p = Arc::new(Pipe { pipeline, bgl });
    c.pipes.insert(k, p.clone());
    p
}

/// The format both textures are viewed in: an sRGB format through its linear sibling (the stored bytes are moved as they are).
fn copy_format(img: &Image) -> TextureFormat {
    crate::resource::srgb_linear_sibling(img.info.gpu).unwrap_or(img.info.gpu)
}

fn view(img: &Image, format: Option<TextureFormat>, dimension: ViewDimension, aspect: TextureAspect, base: u32, layers: u32) -> Option<TextureViewId> {
    img.gpu_view(TextureViewDesc {
        format,
        dimension: Some(dimension),
        aspect,
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: base,
        array_layer_count: Some(layers),
    })
}

fn draw(dev: &Arc<Device>, stream: &mut CommandStream, pipe: &Pipe, src: TextureViewId, (w, h): (u32, u32), reference: Option<u32>) {
    let group = dev.adapter.create_bind_group(&BindGroupDesc { layout: pipe.bgl.id(), entries: vec![BindGroupEntry { binding: 0, resource: BindingResource::TextureView(src) }] });
    stream.release_after_submit(Resource::BindGroup(group));
    stream.pass_command(Command::SetRenderPipeline(pipe.pipeline.id()));
    stream.pass_command(Command::SetViewport { x: 0.0, y: 0.0, width: w as f32, height: h as f32, min_depth: 0.0, max_depth: 1.0 });
    stream.pass_command(Command::SetScissorRect { x: 0, y: 0, width: w, height: h });
    if let Some(r) = reference {
        stream.pass_command(Command::SetStencilReference(r));
    }
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
}

/// Copies the texels of `from` (the layers' texture when `upload`, else the stand-in) into `to` (the other): the passes that draw
/// them (one into the stand-in, or one for each sample layer). Ends the open pass.
fn convert(dev: &Arc<Device>, stream: &mut CommandStream, img: &Image, stand: &Image, upload: bool) {
    stream.end_pass();
    let format = img.info.gpu;
    let size = (img.extent.width, img.extent.height);
    let targets: Vec<u32> = if upload { vec![0] } else { (0..SAMPLES).collect() };
    for sample in targets {
        // The attachment: the stand-in, or the layer of the sample.
        let (dst, src_img) = if upload { (stand, img) } else { (img, stand) };
        let dst_layer = if upload { 0 } else { img.sample_layer(0, sample) };
        let src_dim = if upload { ViewDimension::D2Array } else { ViewDimension::D2 };
        let src_layers = if upload { SAMPLES } else { 1 };
        if !img.info.is_depth_stencil() {
            let f = copy_format(img);
            let raw = (f != format).then_some(f);
            let (Some(at), Some(src)) = (view(dst, raw, ViewDimension::D2, TextureAspect::All, dst_layer, 1), view(src_img, raw, src_dim, TextureAspect::All, 0, src_layers)) else { return };
            let pipe = pipe_for(dev, Key { upload, format: f, part: Part::Color, sample });
            stream.begin_render_pass(RenderPassDesc {
                color: vec![Some(ColorAttachment { view: at, resolve_target: None, depth_slice: None, load: LoadOp::Clear([0.0; 4]), store: true })],
                depth_stencil: None,
                occlusion_query_set: None,
            });
            draw(dev, stream, &pipe, src, size, None);
            stream.end_pass();
            continue;
        }
        let Some(at) = view(dst, None, ViewDimension::D2, TextureAspect::All, dst_layer, 1) else { return };
        let (has_depth, has_stencil) = (format.has_depth(), format.has_stencil());
        stream.begin_render_pass(RenderPassDesc {
            color: Vec::new(),
            depth_stencil: Some(DepthStencilAttachment {
                view: at,
                depth: has_depth.then_some((LoadOp::Clear(0.0), true)),
                stencil: has_stencil.then_some((LoadOp::Clear(0), true)),
                depth_read_only: false,
                stencil_read_only: false,
            }),
            occlusion_query_set: None,
        });
        if has_depth {
            if let Some(src) = view(src_img, None, src_dim, TextureAspect::DepthOnly, 0, src_layers) {
                draw(dev, stream, &pipe_for(dev, Key { upload, format, part: Part::Depth, sample }), src, size, None);
            }
        }
        if has_stencil {
            if let Some(src) = view(src_img, None, src_dim, TextureAspect::StencilOnly, 0, src_layers) {
                for bit in 0..8 {
                    draw(dev, stream, &pipe_for(dev, Key { upload, format, part: Part::StencilBit(bit), sample }), src, size, Some(0xFF));
                }
            }
        }
        stream.end_pass();
    }
}

/// Brings the sample layers of `img` up to date when its stand-in holds newer texels (see the module). Ends the open pass then.
pub fn download(dev: &Arc<Device>, stream: &mut CommandStream, img: &Image) -> bool {
    if fresh(img) != Fresh::StandIn {
        return false;
    }
    let Some(stand) = lock(&img.native).stand_in.clone() else { return false };
    convert(dev, stream, img, &stand, false);
    set_fresh(img, Fresh::Same);
    true
}

/// Brings the stand-in of `img` up to date when its sample layers hold newer texels. Ends the open pass then.
pub fn upload(dev: &Arc<Device>, stream: &mut CommandStream, img: &Image) -> bool {
    if fresh(img) != Fresh::Layers {
        return false;
    }
    let Some(stand) = lock(&img.native).stand_in.clone() else { return false };
    convert(dev, stream, img, &stand, true);
    set_fresh(img, Fresh::Same);
    true
}

/// `vkCmdResolveImage` of the whole of `src`, whose stand-in holds its texels, into the level and layer `(mip, layer)` of `dst` of the
/// same size and format: a pass that loads the stand-in and resolves it into `dst` (WebGPU averages the samples of a float format, as
/// Vulkan's resolve of one does). `false`: not such a resolve (the caller brings the layers up to date and resolves them).
pub fn resolve(dev: &Arc<Device>, stream: &mut CommandStream, src: &Image, dst: &Image, r: &VkImageResolve, mode: &crate::command::ResolveMode) -> bool {
    let _ = dev;
    let whole = r.srcOffset.x == 0
        && r.srcOffset.y == 0
        && r.srcOffset.z == 0
        && r.dstOffset.x == 0
        && r.dstOffset.y == 0
        && r.dstOffset.z == 0
        && (r.extent.width, r.extent.height) == (src.extent.width, src.extent.height)
        && dst.mip_extent(r.dstSubresource.mipLevel).0 == src.extent.width
        && dst.mip_extent(r.dstSubresource.mipLevel).1 == src.extent.height
        && r.srcSubresource.baseArrayLayer == 0
        && r.srcSubresource.layerCount == 1
        && (r.dstSubresource.layerCount == 1 || r.dstSubresource.layerCount == VK_REMAINING_ARRAY_LAYERS && dst.array_layers == r.dstSubresource.baseArrayLayer + 1);
    let plain_dst = dst.samples == 1
        && dst.image_type == VK_IMAGE_TYPE_2D
        && dst.info.gpu == src.info.gpu
        && dst.info.conv == crate::formats::Conv::Direct
        && dst.blocks.is_none()
        && dst.planes.is_empty()
        && !dst.linear
        && !dst.is_sparse()
        && dst.peer_group().is_none()
        && !dst.has_aliases();
    let averaged = src.info.gpu.kind() == FormatKind::Float
        && !src.info.is_depth_stencil()
        && mode.color != VK_RESOLVE_MODE_SAMPLE_ZERO_BIT
        && mode.flags & VK_RESOLVE_IMAGE_SKIP_TRANSFER_FUNCTION_BIT_KHR == 0
        && r.srcSubresource.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT;
    if !(whole && plain_dst && averaged) || fresh(src) != Fresh::StandIn || dst.tex().is_none() {
        return false;
    }
    let Some(stand) = lock(&src.native).stand_in.clone() else { return false };
    let (Some(at), Some(target)) = (
        view(&stand, None, ViewDimension::D2, TextureAspect::All, 0, 1),
        dst.gpu_view(TextureViewDesc {
            format: None,
            dimension: Some(ViewDimension::D2),
            aspect: TextureAspect::All,
            base_mip_level: r.dstSubresource.mipLevel,
            mip_level_count: Some(1),
            base_array_layer: r.dstSubresource.baseArrayLayer,
            array_layer_count: Some(1),
        }),
    ) else {
        return false;
    };
    stream.end_pass();
    stream.begin_render_pass(RenderPassDesc {
        color: vec![Some(ColorAttachment { view: at, resolve_target: Some(target), depth_slice: None, load: LoadOp::Load, store: true })],
        depth_stencil: None,
        occlusion_query_set: None,
    });
    stream.end_pass();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_copies_read_and_write_one_sample_each() {
        let up = wgsl(&Key { upload: true, format: TextureFormat::Rgba8Unorm, part: Part::Color, sample: 0 });
        assert!(up.contains("texture_2d_array<f32>") && up.contains("@builtin(sample_index) si: u32") && up.contains("textureLoad(src, c, i32(si), 0)"));
        let down = wgsl(&Key { upload: false, format: TextureFormat::Depth32Float, part: Part::Depth, sample: 2 });
        assert!(down.contains("texture_depth_multisampled_2d") && down.contains("textureLoad(src, c, 2)") && down.contains("frag_depth"));
        let st = wgsl(&Key { upload: false, format: TextureFormat::Depth24PlusStencil8, part: Part::StencilBit(5), sample: 1 });
        assert!(st.contains("texture_multisampled_2d<u32>") && st.contains(">> 5u") && st.contains("discard"));
        let int = wgsl(&Key { upload: true, format: TextureFormat::Rgba8Uint, part: Part::Color, sample: 0 });
        assert!(int.contains("texture_2d_array<u32>") && int.contains("vec4<u32>"));
    }
}
