//! Image to buffer transfers that WebGPU's copies cannot express, done by a compute shader that samples the texture
//! and writes the Vulkan byte layout.
//!
//! WebGPU copies of depth/stencil textures must cover a whole subresource, cannot read the depth of
//! `depth24plus`, and need 4-byte aligned buffer offsets; the packed color formats (stored as RGBA8 or RG8) have
//! another byte layout than their texture. The shader reads any region of any plane (`textureLoad` has none of those
//! limits) and stores the texels with byte-granular atomics, so any buffer offset, row pitch and image pitch works.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::Arc;

use gpu::shader_stage;
use gpu::{
    buffer_usage, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutRef, BindingResource, BindingType,
    BufferBindingType, BufferCopy, BufferId, Command, CommandStream, ComputePipelineDesc, ComputePipelineRef, Extent3d, ModuleRef, Origin3d,
    PipelineLayoutId, ProgrammableStage, Resource, SampleType, ShaderModuleDesc, ShaderModuleId, TextureAspect, TextureCopy, TextureFormat,
    TextureViewDesc, ViewDimension,
};
use vk_types::*;

use crate::device::Device;
use crate::formats::{Conv, Num, PackedLayout};
use crate::pipeline::VertexConversion;
use crate::depthrange::Range;
use crate::resource::{Buffer, Image};
use crate::packedwrite::{class_types, raw_view_format};
use crate::util::{align_up, lock};

/// One aspect of a depth/stencil format, as the Vulkan buffer layout stores it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Plane {
    /// `D16_UNORM`: 16 bits.
    Depth16,
    /// The depth of `X8_D24_UNORM_PACK32` and `D24_UNORM_S8_UINT`: 24 bits in a 32-bit word.
    Depth24,
    /// `D32_SFLOAT`, also the depth of `D32_SFLOAT_S8_UINT`: the float's bits.
    Depth32,
    /// The depth of a ranged `D32_SFLOAT` image (see [`crate::depthrange`]): the float's bits, of the depth the image stores
    /// in its range.
    Depth32Ranged(Range),
    /// The stencil of any format: 8 bits.
    Stencil,
    /// A packed color format: its channels squeezed to the bit fields of the layout.
    Packed(PackedLayout),
}

impl Plane {
    /// Bytes of one texel in the buffer.
    pub fn bytes(self) -> u32 {
        match self {
            Plane::Depth16 => 2,
            Plane::Depth24 | Plane::Depth32 | Plane::Depth32Ranged(_) => 4,
            Plane::Stencil => 1,
            Plane::Packed(p) => p.bytes,
        }
    }

    fn sample_type(self) -> SampleType {
        match self {
            Plane::Stencil => SampleType::Uint,
            Plane::Packed(p) => match p.num {
                Num::Uint => SampleType::Uint,
                Num::Sint => SampleType::Sint,
                // Loaded, never filtered: the 32-bit float textures have no filtered binding.
                _ => SampleType::UnfilterableFloat,
            },
            _ => SampleType::Depth,
        }
    }

    fn aspect(self) -> TextureAspect {
        match self {
            Plane::Stencil => TextureAspect::StencilOnly,
            Plane::Packed(_) => TextureAspect::All,
            _ => TextureAspect::DepthOnly,
        }
    }

    /// The WGSL type of the texture; only the packed formats come in 3D.
    fn texture_type(self, d3: bool) -> String {
        match self {
            Plane::Stencil => "texture_2d_array<u32>".into(),
            Plane::Packed(p) => {
                let (_, scalar) = class_types(p.num);
                format!("{}<{scalar}>", if d3 { "texture_3d" } else { "texture_2d_array" })
            }
            _ => "texture_depth_2d_array".into(),
        }
    }

    /// WGSL storing the texel at `c`, layer or slice `l`, to the buffer at byte `at`.
    fn load(self, d3: bool) -> String {
        match self {
            Plane::Depth16 => "let v = u32(round(clamp(textureLoad(src, c, l, 0), 0.0, 1.0) * 65535.0));\n    put(at, v, p.a.w);".into(),
            // (A value is the float `v * unorm_step`, as `depthwrite` makes it.) A float multiply can land one step off for large depths: the 24-bit value whose float depth is the nearest to the
            // loaded one is picked among the neighbours of the rounded product. (A depth of 0.5 is the one that lies exactly halfway
            // between two of the values, which the rounding of the 24-bit depths' floats would put on the lower one: halves go up.)
            Plane::Depth24 => "let x = clamp(textureLoad(src, c, l, 0), 0.0, 1.0);\n    let v0 = u32(round(x * 16777215.0));\n    var v = v0;\n    var best = abs(f32(v0) * STEP24 - x);\n    let lo = select(v0 - 1u, 0u, v0 == 0u);\n    for (var t = 0u; t < 3u; t++) {\n      let cand = lo + t;\n      let d = abs(f32(cand) * STEP24 - x);\n      if (cand <= 16777215u && d < best) { best = d; v = cand; }\n    }\n    if (x == 0.5) { v = 8388608u; }\n    if (x >= 1.0) { v = 16777215u; }\n    put(at, v, p.a.w);".replace("STEP24", &crate::formats::unorm_step_wgsl(16777215.0)),
            Plane::Depth32 => "let v = bitcast<u32>(textureLoad(src, c, l, 0));\n    put(at, v, p.a.w);".into(),
            Plane::Depth32Ranged(r) => format!("let v = bitcast<u32>({});\n    put(at, v, p.a.w);", r.load_wgsl("textureLoad(src, c, l, 0)")),
            Plane::Stencil => "let v = textureLoad(src, c, l, 0).x;\n    put(at, v, p.a.w);".into(),
            Plane::Packed(p) => {
                let texel = if d3 { "textureLoad(src, vec3<i32>(c, l), 0)" } else { "textureLoad(src, c, l, 0)" };
                let mut s = format!("let t = {texel};\n");
                // The 32-bit words of the texel, each holding the channels that lie in it.
                for w in 0..p.bytes.div_ceil(4) {
                    let _ = writeln!(s, "    var w{w} = 0u;");
                }
                for (name, (shift, bits)) in ["x", "y", "z", "w"].into_iter().zip(p.channels()) {
                    if bits != 0 {
                        let _ = writeln!(s, "    w{} |= {} << {}u;", shift / 32, pack_field(p.num, &format!("t.{name}"), bits), shift % 32);
                    }
                }
                for w in 0..p.bytes.div_ceil(4) {
                    let _ = writeln!(s, "    put(at + {}u, w{w}, {}u);", w * 4, (p.bytes - w * 4).min(4));
                }
                s
            }
        }
    }
}

/// WGSL for the bits of a field of `bits` bits holding the texture value `e` (not shifted into place).
fn pack_field(num: Num, e: &str, bits: u32) -> String {
    let mask = if bits >= 32 { "0xFFFFFFFFu".to_string() } else { format!("{}u", (1u32 << bits) - 1) };
    match num {
        // The texture holds each channel as 8 bits (see `formats::squeeze`): squeeze them to the field.
        Num::Unorm | Num::Srgb if bits <= 8 => {
            format!("((u32(round(clamp({e}, 0.0, 1.0) * 255.0)) * {}u + 127u) / 255u)", (1u32 << bits) - 1)
        }
        Num::Unorm | Num::Srgb => format!("u32(round(clamp({e}, 0.0, 1.0) * {}.0))", (1u64 << bits) - 1),
        // The value one step below -1 is the minimum of the field (see `packedwrite::channel`); any other beyond -1 is -1.
        Num::Snorm => {
            let max = (1u64 << (bits - 1)) - 1;
            let min = max + 1;
            format!("(bitcast<u32>(select(i32(round(clamp({e}, -1.0, 1.0) * {max}.0)), -{min}i, abs({e} * {max}.0 + {min}.0) < 0.25)) & {mask})")
        }
        Num::Uint => format!("({e} & {mask})"),
        Num::Sint => format!("(bitcast<u32>({e}) & {mask})"),
        // The texture holds whole numbers as floats (out of range, or between two, is clamped, or rounded).
        Num::Uscaled => format!("u32(round(clamp({e}, 0.0, {}.0)))", (1u64 << bits) - 1),
        Num::Sscaled => format!("(bitcast<u32>(i32(round(clamp({e}, -{}.0, {}.0)))) & {mask})", 1u64 << (bits - 1), (1u64 << (bits - 1)) - 1),
        Num::Float if bits == 16 => format!("(pack2x16float(vec2<f32>({e}, 0.0)) & 0xFFFFu)"),
        Num::Float => format!("bitcast<u32>({e})"),
        // (The texture's half float, which the transfers move as bits instead: see `moves_halves`.)
        Num::Ufloat => ufloat_of_half(&format!("(pack2x16float(vec2<f32>({e}, 0.0)) & 0xFFFFu)"), bits),
    }
}

/// The packed color plane of `img`'s `aspect`, when it is stored in another layout than Vulkan's.
pub fn packed_plane_of(img: &Image, aspect: VkImageAspectFlags) -> Option<Plane> {
    match img.info.conv {
        Conv::Packed(p) if aspect == VK_IMAGE_ASPECT_COLOR_BIT => Some(Plane::Packed(p)),
        _ => None,
    }
}

/// The plane that `aspect` of `img` is, when WebGPU's own copies cannot move it (every depth/stencil aspect).
pub fn plane_of(img: &Image, aspect: VkImageAspectFlags) -> Option<Plane> {
    let f = img.info.gpu;
    if aspect == VK_IMAGE_ASPECT_STENCIL_BIT {
        return f.has_stencil().then_some(Plane::Stencil);
    }
    if aspect != VK_IMAGE_ASPECT_DEPTH_BIT {
        return None;
    }
    match f {
        TextureFormat::Depth24PlusStencil8 if img.info.vk == VK_FORMAT_D16_UNORM_S8_UINT => Some(Plane::Depth16),
        TextureFormat::Depth16Unorm => Some(Plane::Depth16),
        TextureFormat::Depth24Plus | TextureFormat::Depth24PlusStencil8 => Some(Plane::Depth24),
        TextureFormat::Depth32Float | TextureFormat::Depth32FloatStencil8 => Some(img.range().map_or(Plane::Depth32, Plane::Depth32Ranged)),
        _ => None,
    }
}

const WGSL_COMMON: &str = "
struct Params { a: vec4<u32>, b: vec4<u32>, c: vec4<u32> }
@group(0) @binding(1) var<storage, read_write> dst: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> p: Params;

fn put(addr: u32, v: u32, n: u32) {
    for (var i = 0u; i < n; i++) {
        let at = addr + i;
        let shift = (at & 3u) * 8u;
        atomicAnd(&dst[at >> 2u], ~(0xFFu << shift));
        atomicOr(&dst[at >> 2u], ((v >> (i * 8u)) & 0xFFu) << shift);
    }
}
";

fn wgsl(plane: Plane, d3: bool) -> String {
    format!(
        "@group(0) @binding(0) var src: {};
{WGSL_COMMON}
// a: origin x, y, z (3D images), texel bytes   b: width, height, layers, row pitch   c: buffer offset, image pitch
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= p.b.x || id.y >= p.b.y || id.z >= p.b.z) {{ return; }}
    let c = vec2<i32>(i32(p.a.x + id.x), i32(p.a.y + id.y));
    let l = i32(p.a.z + id.z);
    let at = p.c.x + id.z * p.c.y + id.y * p.b.w + id.x * p.a.w;
    {}
}}
",
        plane.texture_type(d3),
        plane.load(d3)
    )
}

struct ReadPipeline {
    pipeline: ComputePipelineRef,
    bgl: BindGroupLayoutRef,
}

#[derive(Default)]
pub struct TransferCache {
    /// Plane readbacks, of a 3D image or not.
    read: HashMap<(Plane, bool), Arc<ReadPipeline>>,
    /// Byte copies between two buffers (`false`) and inside one (`true`).
    bytes: HashMap<bool, Arc<ReadPipeline>>,
    /// The copy of the draws of an indirect draw with a count.
    counted: Option<Arc<ReadPipeline>>,
    /// The copy of a rectangle of rows between two buffers.
    rect: Option<Arc<ReadPipeline>>,
    /// The merge of the writes two peer images made to the same texels (see [`merge_words`]).
    merge: Option<Arc<ReadPipeline>>,
    /// The vertex decoder.
    vertex: Option<Arc<ReadPipeline>>,
    /// The bit-exact moves of `R16G16B16_SFLOAT` texels, out of the texture's bytes (`false`) and into them (`true`).
    half3: HashMap<(bool, bool), Arc<ReadPipeline>>,
    /// The unpacking of the texels of a texel buffer of a packed integer format into its mirror's bytes.
    unpacked: HashMap<PackedLayout, Arc<ReadPipeline>>,
}

fn read_pipeline(dev: &Device, plane: Plane, d3: bool) -> Arc<ReadPipeline> {
    let mut c = lock(&dev.transfer);
    if let Some(p) = c.read.get(&(plane, d3)) {
        return p.clone();
    }
    let module: ModuleRef = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk plane readback".into(), wgsl: wgsl(plane, d3) });
    let dimension = if d3 { ViewDimension::D3 } else { ViewDimension::D2Array };
    let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                entry(0, BindingType::Texture { sample_type: plane.sample_type(), view_dimension: dimension, multisampled: false }),
                entry(1, BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 4 }),
                entry(2, BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 48 }),
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = ComputePipelineDesc {
        label: "vk plane readback".into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() },
    };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    let p = Arc::new(ReadPipeline { pipeline, bgl });
    c.read.insert((plane, d3), p.clone());
    p
}

/// Records the transfer of `plane` of the region `r` of `img` into `dst` (a buffer with storage usage), following the
/// buffer layout of `r`.
pub fn read_plane(dev: &Arc<Device>, stream: &mut CommandStream, img: &Arc<Image>, plane: Plane, r: &VkBufferImageCopy, dst: BufferId) {
    if let Plane::Packed(p) = plane {
        if moves_halves(p) {
            return move_half3(dev, stream, img, p, r, dst, false);
        }
    }
    let sub = r.imageSubresource;
    let d3 = img.image_type == VK_IMAGE_TYPE_3D;
    // A 3D image is read slice by slice from the slice at the offset, an array layer by layer from the first one.
    let layers = if d3 {
        r.imageExtent.depth
    } else if sub.layerCount == VK_REMAINING_ARRAY_LAYERS {
        img.array_layers - sub.baseArrayLayer
    } else {
        sub.layerCount
    };
    // (A multisampled image has a layer for each sample of each layer.)
    let (base_layer, layers) = if d3 { (0, layers) } else { (sub.baseArrayLayer * img.samples, layers * img.samples) };
    let Some(view) = img.gpu_view(TextureViewDesc {
        // The bytes of an sRGB texture come out through a view of the linear sibling.
        format: if matches!(plane, Plane::Packed(_)) { raw_view_format(img) } else { None },
        dimension: Some(if d3 { ViewDimension::D3 } else { ViewDimension::D2Array }),
        aspect: plane.aspect(),
        base_mip_level: sub.mipLevel,
        mip_level_count: Some(1),
        base_array_layer: base_layer,
        array_layer_count: if d3 { Some(1) } else { Some(layers) },
    }) else {
        return;
    };
    let (w, h) = (r.imageExtent.width, r.imageExtent.height);
    let row_len = if r.bufferRowLength == 0 { w } else { r.bufferRowLength };
    let img_h = if r.bufferImageHeight == 0 { h } else { r.bufferImageHeight };
    let texel = plane.bytes();
    let row_pitch = row_len * texel;
    let words: [u32; 12] = [
        r.imageOffset.x.max(0) as u32, r.imageOffset.y.max(0) as u32, if d3 { r.imageOffset.z.max(0) as u32 } else { 0 }, texel,
        w, h, layers, row_pitch,
        r.bufferOffset as u32, row_pitch * img_h, 0, 0,
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let pipe = read_pipeline(dev, plane, d3);
    let (ub, uo) = stream.stage(&bytes, 256);
    let group = dev.adapter.create_bind_group(&BindGroupDesc {
        layout: pipe.bgl.id(),
        entries: vec![
            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(view) },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: dst, offset: 0, size: None } },
            BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(48) } },
        ],
    });
    stream.release_after_submit(Resource::BindGroup(group));
    stream.begin_compute_pass();
    stream.pass_command(Command::SetComputePipeline(pipe.pipeline.id()));
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Dispatch { x: w.div_ceil(8), y: h.div_ceil(8), z: layers });
    stream.end_pass();
}

// ---- bit-exact half floats ----

/// Whether `p` is the layout of `R16G16B16_SFLOAT`. Its texture is `Rgba16Float`, whose texels the shaders above would
/// load and store as 32-bit floats, which does not keep the payload of a NaN or a denormal: the random bits of a copy
/// from another format must come back as they went in. The texels move through the texture's own bytes (a WebGPU copy
/// moves them as they are), which a shader puts in the order of Vulkan's layout, or takes from it.
pub fn is_half3(p: PackedLayout) -> bool {
    p.num == Num::Float && p.bytes == 6
}

/// Whether the texels of the layout `p` move through the bytes of its half float texture ([`move_half3`]): `R16G16B16_SFLOAT`
/// ([`is_half3`]), and `B10G11R11_UFLOAT_PACK32` held in half floats (see `formats::set_ufloat_in_halves`), whose fields shifted
/// up are the half floats' bits (a NaN keeps its payload, which a shader's 32-bit float would not).
pub fn moves_halves(p: PackedLayout) -> bool {
    is_half3(p) || p.num == Num::Ufloat
}

/// The padding half of the fourth channel of the texture: 1.0.
const HALF_ONE: u32 = 0x3C00;

/// WGSL of the integer conversion of the half float bits `h` to the field of an unsigned float of `bits` bits (5 of exponent): the
/// mantissa rounded to nearest, which keeps the bits of every value the field holds (and the payload of a NaN). Negative values are 0,
/// NaN stays NaN, infinity infinity, and a finite value the rounding would carry past the largest is the largest.
fn ufloat_of_half(h: &str, bits: u32) -> String {
    let (m, shift) = (bits - 5, 15 - bits);
    let a = format!("({h} & 0x7FFFu)");
    let (inf, max, nan) = (31u32 << m, (30u32 << m) | ((1 << m) - 1), (31u32 << m) | 1);
    let finite = format!("min(({a} + {}u) >> {shift}u, {max}u)", 1u32 << (shift - 1));
    let positive = format!("select(select({finite}, {inf}u, {a} == 0x7C00u), max({a} >> {shift}u, {nan}u), {a} > 0x7C00u)");
    format!("select({positive}, 0u, ({h} & 0x8000u) != 0u && {a} <= 0x7C00u)")
}

/// Reads the Vulkan layout (`to_texture`) or the bytes of the texture, 8 a texel, in rows of a pitch multiple of 256: of
/// `R16G16B16_SFLOAT`, or of `B10G11R11_UFLOAT_PACK32` (`ufloat`).
fn half3_wgsl(ufloat: bool, to_texture: bool) -> String {
    let (decls, body) = if to_texture && ufloat {
        (
            "@group(0) @binding(0) var<storage, read> vk: array<u32>;
@group(0) @binding(1) var<storage, read_write> ct: array<u32>;
fn byte(a: u32) -> u32 { return (vk[a >> 2u] >> ((a & 3u) * 8u)) & 0xFFu; }"
                .to_string(),
            format!(
                "let v = byte(at) | (byte(at + 1u) << 8u) | (byte(at + 2u) << 16u) | (byte(at + 3u) << 24u);
    ct[c] = ((v & 0x7FFu) << 4u) | (((v >> 11u) & 0x7FFu) << 20u);
    ct[c + 1u] = ((v >> 22u) << 5u) | ({HALF_ONE}u << 16u);"
            ),
        )
    } else if to_texture {
        (
            "@group(0) @binding(0) var<storage, read> vk: array<u32>;
@group(0) @binding(1) var<storage, read_write> ct: array<u32>;
fn byte(a: u32) -> u32 { return (vk[a >> 2u] >> ((a & 3u) * 8u)) & 0xFFu; }
fn half(a: u32) -> u32 { return byte(a) | (byte(a + 1u) << 8u); }"
                .to_string(),
            format!(
                "ct[c] = half(at) | (half(at + 2u) << 16u);
    ct[c + 1u] = half(at + 4u) | ({HALF_ONE}u << 16u);"
            ),
        )
    } else if ufloat {
        (
            "@group(0) @binding(0) var<storage, read> ct: array<u32>;
@group(0) @binding(1) var<storage, read_write> vk: array<atomic<u32>>;
fn put(addr: u32, v: u32, n: u32) {
    for (var i = 0u; i < n; i++) {
        let at = addr + i;
        let shift = (at & 3u) * 8u;
        atomicAnd(&vk[at >> 2u], ~(0xFFu << shift));
        atomicOr(&vk[at >> 2u], ((v >> (i * 8u)) & 0xFFu) << shift);
    }
}"
            .to_string(),
            format!(
                "let r = {};
    let g = {};
    let b = {};
    put(at, r | (g << 11u) | (b << 22u), 4u);",
                ufloat_of_half("(ct[c] & 0xFFFFu)", 11),
                ufloat_of_half("(ct[c] >> 16u)", 11),
                ufloat_of_half("(ct[c + 1u] & 0xFFFFu)", 10)
            ),
        )
    } else {
        (
            "@group(0) @binding(0) var<storage, read> ct: array<u32>;
@group(0) @binding(1) var<storage, read_write> vk: array<atomic<u32>>;
fn put(addr: u32, v: u32, n: u32) {
    for (var i = 0u; i < n; i++) {
        let at = addr + i;
        let shift = (at & 3u) * 8u;
        atomicAnd(&vk[at >> 2u], ~(0xFFu << shift));
        atomicOr(&vk[at >> 2u], ((v >> (i * 8u)) & 0xFFu) << shift);
    }
}"
            .to_string(),
            "put(at, ct[c], 4u);
    put(at + 4u, ct[c + 1u] & 0xFFFFu, 2u);"
                .to_string(),
        )
    };
    let vk_bytes = if ufloat { 4 } else { 6 };
    format!(
        "{decls}
// a: width, height, layers, texture row pitch   b: texture image pitch, buffer offset, buffer row pitch, buffer image pitch
struct P {{ a: vec4<u32>, b: vec4<u32> }}
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= p.a.x || id.y >= p.a.y || id.z >= p.a.z) {{ return; }}
    let c = (id.z * p.b.x + id.y * p.a.w + id.x * 8u) >> 2u;
    let at = p.b.y + id.z * p.b.w + id.y * p.b.z + id.x * {vk_bytes}u;
    {body}
}}
"
    )
}

fn half3_pipeline(dev: &Device, ufloat: bool, to_texture: bool) -> Arc<ReadPipeline> {
    let mut c = lock(&dev.transfer);
    if let Some(p) = c.half3.get(&(ufloat, to_texture)) {
        return p.clone();
    }
    let module: ModuleRef = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk half3 texels".into(), wgsl: half3_wgsl(ufloat, to_texture) });
    let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                entry(0, BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 4 }),
                entry(1, BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 4 }),
                entry(2, BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 32 }),
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = ComputePipelineDesc {
        label: "vk half3 texels".into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() },
    };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    let p = Arc::new(ReadPipeline { pipeline, bgl });
    c.half3.insert((ufloat, to_texture), p.clone());
    p
}

/// Moves the region `r` of `img` (of the layout `p`, see [`moves_halves`]) between the texture and `buf` (the Vulkan layout `r`
/// says): out of the texture into `buf` (`to_texture` false), or from `buf` into the texture. Outside a pass; leaves none open.
pub fn move_half3(dev: &Arc<Device>, stream: &mut CommandStream, img: &Arc<Image>, p: PackedLayout, r: &VkBufferImageCopy, buf: BufferId, to_texture: bool) {
    let ufloat = p.num == Num::Ufloat;
    let Some(tex) = img.tex() else { return };
    let sub = r.imageSubresource;
    let d3 = img.image_type == VK_IMAGE_TYPE_3D;
    let layers = if d3 {
        r.imageExtent.depth
    } else if sub.layerCount == VK_REMAINING_ARRAY_LAYERS {
        img.array_layers - sub.baseArrayLayer
    } else {
        sub.layerCount
    };
    let (w, h) = (r.imageExtent.width, r.imageExtent.height);
    if w == 0 || h == 0 || layers == 0 {
        return;
    }
    let row_len = if r.bufferRowLength == 0 { w } else { r.bufferRowLength };
    let img_h = if r.bufferImageHeight == 0 { h } else { r.bufferImageHeight };
    let (vk_row, vk_image) = (row_len * p.bytes, row_len * p.bytes * img_h);
    let (ct_row, ct_image) = (align_up(u64::from(w) * 8, 256) as u32, align_up(u64::from(w) * 8, 256) as u32 * h);
    let usage = buffer_usage::COPY_SRC | buffer_usage::COPY_DST | buffer_usage::STORAGE;
    let tmp = stream.temp_buffer("vk half3 texels", u64::from(ct_image) * u64::from(layers), usage);
    let copy = BufferCopy { buffer: tmp, offset: 0, bytes_per_row: ct_row, rows_per_image: h };
    let at = TextureCopy {
        texture: tex,
        mip_level: sub.mipLevel,
        origin: Origin3d {
            x: r.imageOffset.x.max(0) as u32,
            y: r.imageOffset.y.max(0) as u32,
            z: if d3 { r.imageOffset.z.max(0) as u32 } else { sub.baseArrayLayer * img.samples },
        },
        aspect: TextureAspect::All,
    };
    let size = Extent3d { width: w, height: h, depth_or_array_layers: layers };
    stream.end_pass();
    if !to_texture {
        stream.command(Command::CopyTextureToBuffer { src: at, dst: copy, size });
    }
    let pipe = half3_pipeline(dev, ufloat, to_texture);
    let words: [u32; 8] = [w, h, layers, ct_row, ct_image, r.bufferOffset as u32, vk_row, vk_image];
    let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (ub, uo) = stream.stage(&bytes, 256);
    // (The shader reads what it is moving from: the buffer of the Vulkan layout into the texture's bytes, or the other way round.)
    let (first, second) = if to_texture { (buf, tmp) } else { (tmp, buf) };
    let group = dev.adapter.create_bind_group(&BindGroupDesc {
        layout: pipe.bgl.id(),
        entries: vec![
            BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: first, offset: 0, size: None } },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: second, offset: 0, size: None } },
            BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(32) } },
        ],
    });
    stream.release_after_submit(Resource::BindGroup(group));
    stream.begin_compute_pass();
    stream.pass_command(Command::SetComputePipeline(pipe.pipeline.id()));
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Dispatch { x: w.div_ceil(8), y: h.div_ceil(8), z: layers });
    stream.end_pass();
    if to_texture {
        stream.command(Command::CopyBufferToTexture { src: copy, dst: at, size });
    }
}

// ---- packed texel buffers ----

/// Bytes of a texel of the mirror of a packed integer texel buffer (`Rgba16Uint`, `Rgba16Sint`).
pub const UNPACKED_TEXEL_BYTES: u32 = 8;

/// WGSL that reads the texels of a texel buffer of the packed layout `p` (from byte `p.a.x` of the buffer, `p.a.y` of them) and
/// writes them in the bytes of the mirror: rows of `p.a.z` texels, 16 bits a channel (a channel the format lacks reads zero, alpha one).
fn unpack_wgsl(p: PackedLayout) -> String {
    let field = |(shift, bits): (u32, u32), missing: u32| {
        if bits == 0 {
            return format!("{missing}u");
        }
        match p.num {
            Num::Sint => format!("(bitcast<u32>(extractBits(bitcast<i32>(w), {shift}u, {bits}u)) & 0xFFFFu)"),
            _ => format!("((w >> {shift}u) & {}u)", (1u32 << bits) - 1),
        }
    };
    let [r, g, b, a] = p.channels();
    format!(
        "@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
// a: byte offset in the buffer, texels, texels a row
struct P {{ a: vec4<u32> }}
@group(0) @binding(2) var<uniform> p: P;
fn load(addr: u32) -> u32 {{
    let s = (addr & 3u) * 8u;
    let lo = src[addr >> 2u];
    if (s == 0u) {{ return lo; }}
    return (lo >> s) | (src[(addr >> 2u) + 1u] << (32u - s));
}}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * p.a.z + id.x;
    if (id.x >= p.a.z || i >= p.a.y) {{ return; }}
    let w = load(p.a.x + i * 4u);
    dst[i * 2u] = {} | ({} << 16u);
    dst[i * 2u + 1u] = {} | ({} << 16u);
}}
",
        field(r, 0),
        field(g, 0),
        field(b, 0),
        field(a, 1)
    )
}

fn unpack_pipeline(dev: &Device, p: PackedLayout) -> Arc<ReadPipeline> {
    let mut c = lock(&dev.transfer);
    if let Some(r) = c.unpacked.get(&p) {
        return r.clone();
    }
    let module: ModuleRef = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk unpacked texels".into(), wgsl: unpack_wgsl(p) });
    let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                entry(0, BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 4 }),
                entry(1, BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 4 }),
                entry(2, BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 16 }),
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = ComputePipelineDesc {
        label: "vk unpacked texels".into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() },
    };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    let r = Arc::new(ReadPipeline { pipeline, bgl });
    c.unpacked.insert(p, r.clone());
    r
}

/// Unpacks `texels` texels of the layout `p` from `src` (from byte `offset`) into a new buffer that holds them as the bytes of the
/// mirror's texture, `width` texels a row (the rows are `width * UNPACKED_TEXEL_BYTES` bytes, a multiple of 256 for the widths the
/// mirrors have). Outside a pass; leaves none open. The buffer is for the copy into the mirror.
pub fn unpack_texels(dev: &Arc<Device>, stream: &mut CommandStream, src: BufferId, offset: u64, texels: u32, p: PackedLayout, width: u32) -> BufferId {
    let rows = texels.div_ceil(width);
    let usage = buffer_usage::COPY_SRC | buffer_usage::COPY_DST | buffer_usage::STORAGE;
    let tmp = stream.temp_buffer("vk unpacked texels", u64::from(rows) * u64::from(width) * u64::from(UNPACKED_TEXEL_BYTES), usage);
    let pipe = unpack_pipeline(dev, p);
    let words: [u32; 4] = [offset as u32, texels, width, 0];
    let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (ub, uo) = stream.stage(&bytes, 256);
    let group = dev.adapter.create_bind_group(&BindGroupDesc {
        layout: pipe.bgl.id(),
        entries: vec![
            BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: src, offset: 0, size: None } },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: tmp, offset: 0, size: None } },
            BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(16) } },
        ],
    });
    stream.release_after_submit(Resource::BindGroup(group));
    stream.end_pass();
    stream.begin_compute_pass();
    stream.pass_command(Command::SetComputePipeline(pipe.pipeline.id()));
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Dispatch { x: width.div_ceil(64), y: rows, z: 1 });
    stream.end_pass();
    tmp
}

// ---- byte-granular buffer copies ----

fn bytes_wgsl(same: bool) -> String {
    let src = if same {
        "fn load(at: u32) -> u32 { return atomicLoad(&dst[at >> 2u]); }".to_string()
    } else {
        "@group(0) @binding(0) var<storage, read> src: array<u32>;\nfn load(at: u32) -> u32 { return src[at >> 2u]; }".to_string()
    };
    format!(
        "{src}
@group(0) @binding(1) var<storage, read_write> dst: array<atomic<u32>>;
// a: source offset, destination offset, size, invocations per row
@group(0) @binding(2) var<uniform> p: vec4<u32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x + id.y * p.w;
    if (i >= p.z) {{ return; }}
    let s = p.x + i;
    let d = p.y + i;
    let v = (load(s) >> ((s & 3u) * 8u)) & 0xFFu;
    let shift = (d & 3u) * 8u;
    atomicAnd(&dst[d >> 2u], ~(0xFFu << shift));
    atomicOr(&dst[d >> 2u], v << shift);
}}
"
    )
}

fn bytes_pipeline(dev: &Device, same: bool) -> Arc<ReadPipeline> {
    let mut c = lock(&dev.transfer);
    if let Some(p) = c.bytes.get(&same) {
        return p.clone();
    }
    let module: ModuleRef = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk byte copy".into(), wgsl: bytes_wgsl(same) });
    let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty };
    let mut entries = Vec::new();
    if !same {
        entries.push(entry(0, BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 4 }));
    }
    entries.push(entry(1, BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 4 }));
    entries.push(entry(2, BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 16 }));
    let bgl = dev.cache.bind_group_layout(&dev.adapter, &BindGroupLayoutDesc { entries });
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = ComputePipelineDesc {
        label: "vk byte copy".into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() },
    };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    let p = Arc::new(ReadPipeline { pipeline, bgl });
    c.bytes.insert(same, p.clone());
    p
}

// ---- indirect draws with a count ----

/// The draws of `vkCmdDraw[Indexed]IndirectCount`: the first `count` of `max` draws are copied (packed) to the
/// indirect buffer WebGPU draws from, the others are made empty (zero vertices, zero instances).
const COUNTED_WGSL: &str = "
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read> cnt: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
// source word, source stride in words, count word, words per draw, draws, ...
struct P { src: u32, stride: u32, count: u32, words: u32, max: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let i = id.x + id.y * groups.x * 64u;
    if (i >= p.max) { return; }
    let live = i < cnt[p.count];
    for (var w = 0u; w < p.words; w = w + 1u) {
        dst[i * p.words + w] = select(0u, src[p.src + i * p.stride + w], live);
    }
}
";

fn counted_pipeline(dev: &Device) -> Arc<ReadPipeline> {
    let mut c = lock(&dev.transfer);
    if let Some(p) = &c.counted {
        return p.clone();
    }
    let module: ModuleRef = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk counted draws".into(), wgsl: COUNTED_WGSL.into() });
    let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty };
    let storage = |ty| BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: 4 };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                entry(0, storage(BufferBindingType::ReadOnlyStorage)),
                entry(1, storage(BufferBindingType::ReadOnlyStorage)),
                entry(2, storage(BufferBindingType::Storage)),
                entry(3, BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 32 }),
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = ComputePipelineDesc {
        label: "vk counted draws".into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() },
    };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    let p = Arc::new(ReadPipeline { pipeline, bgl });
    c.counted = Some(p.clone());
    p
}

/// The indirect buffer of the first `count` of `max` draws of `words` words each that start at byte `offset` of
/// `args`, `stride` bytes apart, where `count` is the word at byte `count_offset` of `counts`; the draws past the
/// count are empty. The buffer holds the draws back to back (`words * 4` bytes each).
#[allow(clippy::too_many_arguments)]
pub fn counted_draws(
    dev: &Arc<Device>,
    stream: &mut CommandStream,
    args: BufferId,
    offset: u64,
    stride: u64,
    counts: BufferId,
    count_offset: u64,
    max: u32,
    words: u32,
) -> BufferId {
    let out = stream.temp_buffer("vk counted draws", u64::from(max) * u64::from(words) * 4, gpu::buffer_usage::STORAGE | gpu::buffer_usage::INDIRECT);
    let pipe = counted_pipeline(dev);
    let groups = u64::from(max).div_ceil(64);
    let (gx, gy) = (groups.clamp(1, 65535) as u32, groups.div_ceil(65535).max(1) as u32);
    let params: [u32; 8] = [(offset / 4) as u32, (stride / 4) as u32, (count_offset / 4) as u32, words, max, 0, 0, 0];
    let bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (ub, uo) = stream.stage(&bytes, 256);
    let buffer = |binding, buffer, offset, size| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset, size } };
    let group = dev.adapter.create_bind_group(&BindGroupDesc {
        layout: pipe.bgl.id(),
        entries: vec![buffer(0, args, 0, None), buffer(1, counts, 0, None), buffer(2, out, 0, None), buffer(3, ub, uo, Some(32))],
    });
    stream.release_after_submit(Resource::BindGroup(group));
    stream.begin_compute_pass();
    stream.pass_command(Command::SetComputePipeline(pipe.pipeline.id()));
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Dispatch { x: gx, y: gy, z: 1 });
    stream.end_pass();
    out
}

/// Copies `size` bytes from byte `src_offset` of `src` to byte `dst_offset` of `dst`, at any alignment (WebGPU's
/// own buffer copies need multiples of 4). Overlapping ranges of one buffer are as undefined as in Vulkan.
pub fn copy_bytes(dev: &Arc<Device>, stream: &mut CommandStream, src: BufferId, src_offset: u64, dst: BufferId, dst_offset: u64, size: u64) {
    if size == 0 {
        return;
    }
    let same = src == dst;
    let pipe = bytes_pipeline(dev, same);
    let groups = size.div_ceil(64);
    let (gx, gy) = (groups.min(65535) as u32, groups.div_ceil(65535) as u32);
    let words: [u32; 4] = [src_offset as u32, dst_offset as u32, size as u32, gx * 64];
    let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (ub, uo) = stream.stage(&bytes, 256);
    let mut entries = Vec::new();
    if !same {
        entries.push(BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: src, offset: 0, size: None } });
    }
    entries.push(BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: dst, offset: 0, size: None } });
    entries.push(BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(16) } });
    let group = dev.adapter.create_bind_group(&BindGroupDesc { layout: pipe.bgl.id(), entries });
    stream.release_after_submit(Resource::BindGroup(group));
    stream.begin_compute_pass();
    stream.pass_command(Command::SetComputePipeline(pipe.pipeline.id()));
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Dispatch { x: gx, y: gy, z: 1 });
    stream.end_pass();
}

// ---- merging the writes of two peer images ----

/// `acc ^= other ^ base`: `base` holds the texels before a draw or dispatch, `other` and `acc` what two views of them made of
/// it. The bits each wrote differ from `base`, so where the two wrote different texels `acc` ends with both writes.
const MERGE_WGSL: &str = "
@group(0) @binding(0) var<storage, read> base: array<u32>;
@group(0) @binding(1) var<storage, read> other: array<u32>;
@group(0) @binding(2) var<storage, read_write> acc: array<u32>;
// words, invocations per row
@group(0) @binding(3) var<uniform> p: vec4<u32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * p.y;
    if (i >= p.x) { return; }
    acc[i] = acc[i] ^ other[i] ^ base[i];
}
";

fn merge_pipeline(dev: &Device) -> Arc<ReadPipeline> {
    let mut c = lock(&dev.transfer);
    if let Some(p) = &c.merge {
        return p.clone();
    }
    let module: ModuleRef = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk peer merge".into(), wgsl: MERGE_WGSL.into() });
    let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty };
    let storage = |read_only| BindingType::Buffer { ty: if read_only { BufferBindingType::ReadOnlyStorage } else { BufferBindingType::Storage }, has_dynamic_offset: false, min_binding_size: 4 };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                entry(0, storage(true)),
                entry(1, storage(true)),
                entry(2, storage(false)),
                entry(3, BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 16 }),
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = ComputePipelineDesc {
        label: "vk peer merge".into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() },
    };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    let p = Arc::new(ReadPipeline { pipeline, bgl });
    c.merge = Some(p.clone());
    p
}

/// Merges the writes of `other` into `acc` (`words` 32-bit words of each): `acc ^= other ^ base`.
pub fn merge_words(dev: &Arc<Device>, stream: &mut CommandStream, base: BufferId, other: BufferId, acc: BufferId, words: u64) {
    if words == 0 {
        return;
    }
    let pipe = merge_pipeline(dev);
    let groups = words.div_ceil(64);
    let (gx, gy) = (groups.min(65535) as u32, groups.div_ceil(65535) as u32);
    let uniform: Vec<u8> = [words as u32, gx * 64, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let (ub, uo) = stream.stage(&uniform, 256);
    let buffer = |binding, buffer| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset: 0, size: None } };
    let group = dev.adapter.create_bind_group(&BindGroupDesc {
        layout: pipe.bgl.id(),
        entries: vec![buffer(0, base), buffer(1, other), buffer(2, acc), BindGroupEntry { binding: 3, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(16) } }],
    });
    stream.release_after_submit(Resource::BindGroup(group));
    stream.begin_compute_pass();
    stream.pass_command(Command::SetComputePipeline(pipe.pipeline.id()));
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Dispatch { x: gx, y: gy, z: 1 });
    stream.end_pass();
}

// ---- partial writes of depth and stencil planes ----

/// Copies a rectangle of bytes (`rows` rows of `width` bytes, in `layers` layers) between two buffers, one thread a byte.
const RECT_WGSL: &str = "
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<atomic<u32>>;
// a: source offset, row pitch, layer pitch, width   b: destination offset, row pitch, layer pitch, rows   c: layers
struct P { a: vec4<u32>, b: vec4<u32>, c: vec4<u32> }
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= p.a.w || id.y >= p.b.w || id.z >= p.c.x) { return; }
    let s = p.a.x + id.z * p.a.z + id.y * p.a.y + id.x;
    let d = p.b.x + id.z * p.b.z + id.y * p.b.y + id.x;
    let v = (src[s >> 2u] >> ((s & 3u) * 8u)) & 0xFFu;
    let shift = (d & 3u) * 8u;
    atomicAnd(&dst[d >> 2u], ~(0xFFu << shift));
    atomicOr(&dst[d >> 2u], v << shift);
}
";

fn rect_pipeline(dev: &Device) -> Arc<ReadPipeline> {
    let mut c = lock(&dev.transfer);
    if let Some(p) = &c.rect {
        return p.clone();
    }
    let module: ModuleRef = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk rect copy".into(), wgsl: RECT_WGSL.into() });
    let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                entry(0, BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 4 }),
                entry(1, BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 4 }),
                entry(2, BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 48 }),
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = ComputePipelineDesc {
        label: "vk rect copy".into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() },
    };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    let p = Arc::new(ReadPipeline { pipeline, bgl });
    c.rect = Some(p.clone());
    p
}

/// The plane of `aspect` of `img` when no draw can write it, so a write is a copy: WebGPU copies into a depth or stencil
/// aspect must cover the whole subresource, in one copy.
pub fn copied_plane(img: &Image, aspect: VkImageAspectFlags) -> Option<Plane> {
    match aspect {
        VK_IMAGE_ASPECT_STENCIL_BIT => img.info.gpu.has_stencil().then_some(Plane::Stencil),
        VK_IMAGE_ASPECT_DEPTH_BIT if img.info.gpu == TextureFormat::Depth16Unorm => Some(Plane::Depth16),
        _ => None,
    }
}

/// The plane of the region `r` of `img` when it is written into only a part of a subresource whose aspect no draw can
/// write (see [`copied_plane`]).
pub fn partial_write_plane(img: &Image, r: &VkBufferImageCopy) -> Option<Plane> {
    let plane = copied_plane(img, r.imageSubresource.aspectMask)?;
    let (w, h, _) = img.mip_extent(r.imageSubresource.mipLevel);
    let whole = r.imageOffset.x == 0 && r.imageOffset.y == 0 && r.imageExtent.width == w && r.imageExtent.height == h;
    (!whole).then_some(plane)
}

/// Writes the region `r` of `plane` of `img` from `src` (a buffer with storage usage) laid out as `r` says, through a
/// scratch copy of the whole subresource: it is read out (unless the region is all of it), the region's rows are put over it
/// and the whole is copied back.
pub fn write_plane_partial(dev: &Arc<Device>, stream: &mut CommandStream, img: &Arc<Image>, plane: Plane, r: &VkBufferImageCopy, src: BufferId) {
    let Some(tex) = img.tex() else { return };
    let sub = r.imageSubresource;
    let layers = if sub.layerCount == VK_REMAINING_ARRAY_LAYERS { img.array_layers - sub.baseArrayLayer } else { sub.layerCount };
    let (mw, mh, _) = img.mip_extent(sub.mipLevel);
    let (ox, oy) = (r.imageOffset.x.max(0) as u32, r.imageOffset.y.max(0) as u32);
    if ox >= mw || oy >= mh || r.imageExtent.width == 0 || r.imageExtent.height == 0 || layers == 0 {
        return;
    }
    // (A multisampled image has a layer for each sample of each layer: the scratch and the copies back hold those.)
    let texture_layers = layers * img.samples;
    let (w, h) = (r.imageExtent.width.min(mw - ox), r.imageExtent.height.min(mh - oy));
    let texel = plane.bytes();
    // The scratch holds the subresource's layers back to back, rows at WebGPU's pitch.
    let row_pitch = (mw * texel).next_multiple_of(256);
    let layer_bytes = u64::from(row_pitch) * u64::from(mh);
    let scratch = stream.temp_buffer("vk partial plane", layer_bytes * u64::from(texture_layers), gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_SRC | gpu::buffer_usage::COPY_DST);
    let whole = VkBufferImageCopy {
        bufferOffset: 0,
        bufferRowLength: row_pitch / texel,
        bufferImageHeight: mh,
        imageSubresource: VkImageSubresourceLayers { layerCount: layers, ..sub },
        imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
        imageExtent: VkExtent3D { width: mw, height: mh, depth: 1 },
    };
    // (A region that covers the subresource leaves nothing of it to keep: the scratch is zeroed.)
    if ox != 0 || oy != 0 || w != mw || h != mh {
        read_plane(dev, stream, img, plane, &whole, scratch);
    }

    let src_row = u64::from(if r.bufferRowLength == 0 { r.imageExtent.width } else { r.bufferRowLength }) * u64::from(texel);
    let src_layer = src_row * u64::from(if r.bufferImageHeight == 0 { r.imageExtent.height } else { r.bufferImageHeight });
    let words: [u32; 12] = [
        r.bufferOffset as u32, src_row as u32, src_layer as u32, w * texel,
        oy * row_pitch + ox * texel, row_pitch, layer_bytes as u32, h,
        texture_layers, 0, 0, 0,
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let pipe = rect_pipeline(dev);
    let (ub, uo) = stream.stage(&bytes, 256);
    let group = dev.adapter.create_bind_group(&BindGroupDesc {
        layout: pipe.bgl.id(),
        entries: vec![
            BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: src, offset: 0, size: None } },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: scratch, offset: 0, size: None } },
            BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(48) } },
        ],
    });
    stream.release_after_submit(Resource::BindGroup(group));
    stream.begin_compute_pass();
    stream.pass_command(Command::SetComputePipeline(pipe.pipeline.id()));
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Dispatch { x: (w * texel).div_ceil(64), y: h, z: texture_layers });
    stream.end_pass();

    stream.command(Command::CopyBufferToTexture {
        src: gpu::BufferCopy { buffer: scratch, offset: 0, bytes_per_row: row_pitch, rows_per_image: mh },
        dst: gpu::TextureCopy {
            texture: tex,
            mip_level: sub.mipLevel,
            origin: gpu::Origin3d { x: 0, y: 0, z: sub.baseArrayLayer * img.samples },
            aspect: plane.aspect(),
        },
        size: gpu::Extent3d { width: mw, height: mh, depth_or_array_layers: texture_layers },
    });
}

// ---- vertex fetch emulation ----

/// Attributes one decoding dispatch handles (WebGPU allows 16 vertex attributes).
const VERTEX_ATTRS: usize = 16;
/// Bytes of the parameters: two vectors, then four words of header and four of field per attribute.
const VERTEX_PARAMS_BYTES: u64 = (8 + 8 * VERTEX_ATTRS as u64) * 4;
/// The largest window of the source buffer one dispatch binds (WebGPU's default storage binding is 128 MiB).
const VERTEX_WINDOW: u64 = 64 << 20;

/// Decodes the attributes of a vertex format WebGPU cannot fetch into 32-bit components, one thread a vertex.
///
/// `a`: window-relative byte address of the first vertex, source stride, vertices, invocations per row.
/// `b`: decoded vertex stride in words, first vertex, attributes.
/// An attribute: `head`: source byte offset, decoded word offset, components, `formats::VNum`; `f`: bit offset
/// (low byte) and width (above it) of the field of each component.
const VERTEX_WGSL: &str = "
struct Attr { head: vec4<u32>, f: vec4<u32> }
struct Params { a: vec4<u32>, b: vec4<u32>, attrs: array<Attr, ATTRS> }
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;

fn byte(a: u32) -> u32 { return (src[a >> 2u] >> ((a & 3u) * 8u)) & 0xFFu; }

fn field(base: u32, shift: u32, bits: u32) -> u32 {
    let first = shift >> 3u;
    let last = (shift + bits + 7u) >> 3u;
    var w = 0u;
    for (var i = first; i < last; i++) { w |= byte(base + i) << ((i - first) * 8u); }
    let mask = select((1u << bits) - 1u, 0xFFFFFFFFu, bits >= 32u);
    return (w >> (shift & 7u)) & mask;
}

fn sext(v: u32, bits: u32) -> i32 {
    let s = 32u - bits;
    return bitcast<i32>(v << s) >> s;
}

fn ufloat(v: u32, bits: u32) -> f32 {
    let mb = bits - 5u;
    let e = (v >> mb) & 31u;
    let m = v & ((1u << mb) - 1u);
    if (e == 0u) { return f32(m) / f32(1u << mb) * 6.103515625e-5; }
    if (e == 31u) { return bitcast<f32>(0x7F800000u | (m << (23u - mb))); }
    return (1.0 + f32(m) / f32(1u << mb)) * exp2(f32(e) - 15.0);
}

fn srgb_to_linear(x: f32) -> f32 {
    return select(pow((x + 0.055) / 1.055, 2.4), x / 12.92, x <= 0.04045);
}

fn decode(num: u32, v: u32, bits: u32, lin: bool) -> u32 {
    switch (num) {
        case 0u: { return bitcast<u32>(f32(v) / f32((1u << bits) - 1u)); }
        case 1u: { return bitcast<u32>(max(f32(sext(v, bits)) / f32((1u << (bits - 1u)) - 1u), -1.0)); }
        case 2u: { return bitcast<u32>(f32(v)); }
        case 3u: { return bitcast<u32>(f32(sext(v, bits))); }
        case 4u: { return v; }
        case 5u: { return bitcast<u32>(sext(v, bits)); }
        case 6u: { return bitcast<u32>(unpack2x16float(v & 0xFFFFu).x); }
        case 8u: {
            let u = f32(v) / f32((1u << bits) - 1u);
            return bitcast<u32>(select(u, srgb_to_linear(u), lin));
        }
        default: { return bitcast<u32>(ufloat(v, bits)); }
    }
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * p.a.w;
    if (i >= p.a.z) { return; }
    let base = p.a.x + i * p.a.y;
    let out = (p.b.y + i) * p.b.x;
    for (var k = 0u; k < p.b.z; k++) {
        let a = p.attrs[k];
        for (var c = 0u; c < a.head.z; c++) {
            let f = a.f[c];
            let bits = f >> 8u;
            dst[out + a.head.y + c] = decode(a.head.w, field(base + a.head.x, f & 255u, bits), bits, p.b.w != 0u && c < 3u);
        }
    }
}
";

fn vertex_pipeline(dev: &Device) -> Arc<ReadPipeline> {
    let mut c = lock(&dev.transfer);
    if let Some(p) = &c.vertex {
        return p.clone();
    }
    let wgsl = VERTEX_WGSL.replace("ATTRS", &VERTEX_ATTRS.to_string());
    let module: ModuleRef = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk vertex decode".into(), wgsl });
    let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                entry(0, BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: false, min_binding_size: 4 }),
                entry(1, BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 4 }),
                entry(2, BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: VERTEX_PARAMS_BYTES }),
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = ComputePipelineDesc {
        label: "vk vertex decode".into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() },
    };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    let p = Arc::new(ReadPipeline { pipeline, bgl });
    c.vertex = Some(p.clone());
    p
}

/// Decodes the emulated attributes `conv` of the vertex binding at byte `off` of `buf` (vertices `stride` bytes apart)
/// into a buffer of the layout the slot declares: vertex `v` at `v * decoded stride`. `range` is the vertices a direct
/// draw fetches (first, count); any other draw gets every vertex the buffer holds. The caller has ended the open
/// render pass. `None` when the buffer has no WebGPU buffer or the attributes are too many.
pub fn convert_vertices(
    dev: &Arc<Device>,
    stream: &mut CommandStream,
    buf: &Arc<Buffer>,
    off: u64,
    conv: &VertexConversion,
    stride: u32,
    range: Option<(u32, u32)>,
) -> Option<BufferId> {
    let src = buf.gpu()?;
    if conv.attrs.is_empty() || conv.attrs.len() > VERTEX_ATTRS {
        return None;
    }
    let dst_stride = conv.attrs.iter().map(|a| (a.dst_offset + a.emu.out_bytes()) as u64).max()?;
    let max_end = conv.attrs.iter().map(|a| (a.src_offset + a.emu.bytes) as u64).max()?;
    let min_off = conv.attrs.iter().map(|a| a.src_offset as u64).min()?;
    // Vertices the buffer holds from `off`; a binding with stride 0 has one, which every vertex reads.
    let avail: u64 = if buf.size < off + max_end {
        0
    } else if stride == 0 {
        1
    } else {
        (buf.size - off - max_end) / stride as u64 + 1
    };
    let (first, count) = if stride == 0 {
        (0, avail)
    } else {
        match range {
            Some((f, n)) => (f as u64, (n as u64).min(avail.saturating_sub(f as u64))),
            None => (0, avail),
        }
    };
    let dst = stream.scratch_buffer("vk decoded vertices", ((first + count) * dst_stride).max(16), gpu::buffer_usage::STORAGE | gpu::buffer_usage::VERTEX);
    let pipe = vertex_pipeline(dev);
    let step = if stride == 0 { 1 } else { (VERTEX_WINDOW.saturating_sub(max_end) / stride as u64).max(1) };
    let mut done = 0u64;
    while done < count {
        let n = step.min(count - done);
        let e0 = first + done;
        let base = off + e0 * stride as u64;
        let lo = base + min_off;
        let hi = base + (n - 1) * stride as u64 + max_end;
        // The window starts at an offset WebGPU accepts for a storage binding.
        let win = lo & !255;
        let bind = (hi - win).next_multiple_of(4).min(buf.gpu_size() - win);
        let groups = n.div_ceil(64);
        let (gx, gy) = (groups.min(65535) as u32, groups.div_ceil(65535) as u32);
        let mut words = vec![0u32; 8 + 8 * VERTEX_ATTRS];
        words[0] = base.wrapping_sub(win) as u32;
        words[1] = stride;
        words[2] = n as u32;
        words[3] = gx * 64;
        words[4] = (dst_stride / 4) as u32;
        words[5] = e0 as u32;
        words[6] = conv.attrs.len() as u32;
        // The sRGB formats are linearized when maintenance10 is enabled.
        words[7] = dev.enabled.linear_srgb_vertices() as u32;
        for (k, a) in conv.attrs.iter().enumerate() {
            let o = 8 + 8 * k;
            words[o] = a.src_offset;
            words[o + 1] = a.dst_offset / 4;
            words[o + 2] = a.emu.comps;
            words[o + 3] = a.emu.num as u32;
            for c in 0..4 {
                words[o + 4 + c] = a.emu.field_word(c);
            }
        }
        let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (ub, uo) = stream.stage(&bytes, 256);
        let group = dev.adapter.create_bind_group(&BindGroupDesc {
            layout: pipe.bgl.id(),
            entries: vec![
                BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: src, offset: win, size: Some(bind) } },
                BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: dst, offset: 0, size: None } },
                BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(VERTEX_PARAMS_BYTES) } },
            ],
        });
        stream.release_after_submit(Resource::BindGroup(group));
        stream.begin_compute_pass();
        stream.pass_command(Command::SetComputePipeline(pipe.pipeline.id()));
        stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        stream.pass_command(Command::Dispatch { x: gx, y: gy, z: 1 });
        stream.end_pass();
        done += n;
    }
    Some(dst)
}

/// The region of an indirect copy to a 3D image, whose slices are the `baseArrayLayer` and `layerCount` of the subresource (to the
/// end with `VK_REMAINING_ARRAY_LAYERS`): the `imageOffset.z` and `imageExtent.depth` of the command are not taken as they are only
/// known when the copy executes. `depth` is that of the mip level.
pub fn indirect_slices(sub: VkImageSubresourceLayers, depth: u32, mut offset: VkOffset3D, mut extent: VkExtent3D) -> (VkImageSubresourceLayers, VkOffset3D, VkExtent3D) {
    let layers = if sub.layerCount == VK_REMAINING_ARRAY_LAYERS { depth.saturating_sub(sub.baseArrayLayer) } else { sub.layerCount };
    (offset.z, extent.depth) = (sub.baseArrayLayer as i32, layers);
    (VkImageSubresourceLayers { baseArrayLayer: 0, layerCount: 1, ..sub }, offset, extent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::VNum;

    #[test]
    fn a_packed_texel_buffer_is_unpacked_a_field_to_a_channel() {
        let layout = |f| match crate::formats::format_info(f).unwrap().conv {
            Conv::Packed(p) => p,
            Conv::Direct => panic!("{f} is direct"),
        };
        let uint = unpack_wgsl(layout(VK_FORMAT_A2B10G10R10_UINT_PACK32));
        assert!(uint.contains("dst[i * 2u] = ((w >> 0u) & 1023u) | (((w >> 10u) & 1023u) << 16u);"), "{uint}");
        assert!(uint.contains("dst[i * 2u + 1u] = ((w >> 20u) & 1023u) | (((w >> 30u) & 3u) << 16u);"), "{uint}");
        // The red field of the other order lies high; a signed field is sign-extended to the 16 bits of the texture.
        let sint = unpack_wgsl(layout(VK_FORMAT_A2R10G10B10_SINT_PACK32));
        assert!(sint.contains("extractBits(bitcast<i32>(w), 20u, 10u)"), "{sint}");
        assert!(sint.contains("extractBits(bitcast<i32>(w), 30u, 2u)"), "{sint}");
    }

    #[test]
    fn byte_copy_shaders_read_the_source_one_way_or_the_other() {
        assert!(bytes_wgsl(true).contains("atomicLoad"));
        assert!(bytes_wgsl(false).contains("var<storage, read> src"));
    }

    #[test]
    fn the_vertex_decoder_names_every_numeric_class() {
        for num in [VNum::Unorm, VNum::Snorm, VNum::Uscaled, VNum::Sscaled, VNum::Uint, VNum::Sint, VNum::Sfloat, VNum::Ufloat, VNum::Srgb] {
            let case = format!("case {}u:", num as u32);
            assert!(VERTEX_WGSL.contains(&case) || num == VNum::Ufloat, "{num:?}");
        }
        assert!(VERTEX_WGSL.contains("array<Attr, ATTRS>"));
        assert_eq!(VERTEX_PARAMS_BYTES, 8 * 4 + 16 * 32);
    }

    #[test]
    fn an_indirect_copy_to_a_3d_image_takes_its_slices_from_the_subresource() {
        let sub = |base, count| VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 1, baseArrayLayer: base, layerCount: count };
        let at = |z| VkOffset3D { x: 3, y: 4, z };
        let size = |depth| VkExtent3D { width: 5, height: 6, depth };
        // (A command that names the slice twice, in the subresource and in the offset, writes it once.)
        let (s, o, e) = indirect_slices(sub(7, 1), 16, at(7), size(1));
        assert_eq!((s.baseArrayLayer, s.layerCount, s.mipLevel), (0, 1, 1));
        assert_eq!((o.x, o.y, o.z, e.width, e.height, e.depth), (3, 4, 7, 5, 6, 1));
        let (_, o, e) = indirect_slices(sub(0, 16), 16, at(0), size(1));
        assert_eq!((o.z, e.depth), (0, 16));
        let (_, o, e) = indirect_slices(sub(2, VK_REMAINING_ARRAY_LAYERS), 16, at(9), size(9));
        assert_eq!((o.z, e.depth), (2, 14));
    }

    #[test]
    fn plane_sizes() {
        assert_eq!([Plane::Depth16.bytes(), Plane::Depth24.bytes(), Plane::Depth32.bytes(), Plane::Stencil.bytes()], [2, 4, 4, 1]);
    }

    #[test]
    fn shaders_name_their_texture_type() {
        assert!(wgsl(Plane::Stencil, false).contains("texture_2d_array<u32>"));
        assert!(wgsl(Plane::Depth24, false).contains("16777215.0"));
        assert!(wgsl(Plane::Depth32, false).contains("bitcast<u32>"));
    }

    #[test]
    fn packed_planes_squeeze_each_channel_into_its_field() {
        let rgb565 = PackedLayout { bytes: 2, r: (11, 5), g: (5, 6), b: (0, 5), a: (0, 0), num: Num::Unorm };
        let s = wgsl(Plane::Packed(rgb565), false);
        assert!(s.contains("texture_2d_array<f32>"));
        assert!(s.contains("(u32(round(clamp(t.x, 0.0, 1.0) * 255.0)) * 31u + 127u) / 255u) << 11u"), "{s}");
        assert!(s.contains("(u32(round(clamp(t.y, 0.0, 1.0) * 255.0)) * 63u + 127u) / 255u) << 5u"), "{s}");
        assert!(s.contains("(u32(round(clamp(t.z, 0.0, 1.0) * 255.0)) * 31u + 127u) / 255u) << 0u"), "{s}");
        assert!(!s.contains("t.w"), "the format has no alpha: {s}");
        assert!(s.contains("put(at + 0u, w0, 2u);"), "{s}");
        assert!(wgsl(Plane::Packed(rgb565), true).contains("texture_3d<f32>"));
    }

    #[test]
    fn wide_planes_store_a_word_at_a_time_in_the_class_of_the_texture() {
        let rgb16 = PackedLayout { bytes: 6, r: (0, 16), g: (16, 16), b: (32, 16), a: (0, 0), num: Num::Uint };
        let s = wgsl(Plane::Packed(rgb16), false);
        assert!(s.contains("texture_2d_array<u32>"), "{s}");
        assert!(s.contains("w0 |= (t.x & 65535u) << 0u;"), "{s}");
        assert!(s.contains("w0 |= (t.y & 65535u) << 16u;"), "{s}");
        assert!(s.contains("w1 |= (t.z & 65535u) << 0u;"), "{s}");
        assert!(s.contains("put(at + 0u, w0, 4u);") && s.contains("put(at + 4u, w1, 2u);"), "{s}");
        let snorm = PackedLayout { bytes: 4, r: (0, 10), g: (10, 10), b: (20, 10), a: (30, 2), num: Num::Snorm };
        let s = wgsl(Plane::Packed(snorm), false);
        assert!(s.contains("w0 |= (bitcast<u32>(select(i32(round(clamp(t.x, -1.0, 1.0) * 511.0)), -512i, abs(t.x * 511.0 + 512.0) < 0.25)) & 1023u) << 0u;"), "{s}");
        let float = PackedLayout { bytes: 12, r: (0, 32), g: (32, 32), b: (64, 32), a: (0, 0), num: Num::Float };
        assert!(wgsl(Plane::Packed(float), false).contains("w2 |= bitcast<u32>(t.z) << 0u;"));
    }
}
