//! What the sampled images a pipeline reads by hand are read from (see `gl_shader::spirv::frontend::bindless`): the texels of the images in
//! one storage buffer, which the images are copied into when they have changed, and the descriptors of each draw in another.
//!
//! The table a draw binds (`vk_blt`, words): 16 of zeros (the descriptor of what is not bound), two for each table of the pipeline (the
//! word of its first descriptor, and how many it has), then the descriptors and the levels of the images:
//!
//! ```text
//!  a texture (16 words):                                     a sampler (12 words): the words of `sampler_state::record`
//!   0 word of the image's levels (offset word, pitch bytes)   (border, swizzle, flags, bias, wrap word, LODs), with in word 10
//!   1 format | 256 uscaled | 512 sscaled | 1024 integers       the anisotropy, and in the flags 1 << 26 for unnormalized coordinates
//!   2..4 width, height, depth of the image
//!   5 layers of the view  6 its levels  7 its first level  8 its first layer
//!   9 samples  10 swizzle (1 << 12: it applies)  11 dimension (0 1D, 1 2D, 2 3D, 3 cube)
//!   12 the view's minimum LOD  15 bytes of a texel
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use gpu::{buffer_usage, BufferDesc, BufferId, Command, CommandStream, Extent3d, Resource, TextureAspect, TextureFormat, TextureId};
use vk_types::*;

use crate::device::Device;
use crate::formats::FormatInfo;
use crate::resource::{Image, ImageView};
use crate::transfer::Plane;
use crate::util::diag;

/// The `set` of the two group entries of a pipeline that reads images by hand.
pub const BINDLESS_SET: u32 = u32::MAX;
/// Bytes of the first texel buffer of a device (it grows up to what a binding holds).
const FIRST_BYTES: u64 = 1 << 24;
pub const TEXTURE_WORDS: usize = 16;
pub const SAMPLER_WORDS: usize = 12;
/// The first word after the descriptor of what is not bound.
pub const HEADER_WORD: usize = 16;

/// A code of `bindless.wgsl`'s `_bl_decode`, and the bytes of a texel.
pub fn format_code(f: TextureFormat) -> Option<(u32, u32)> {
    use TextureFormat as T;
    Some(match f {
        T::R8Unorm => (1, 1),
        T::R8Snorm => (2, 1),
        T::R8Uint => (3, 1),
        T::R8Sint => (4, 1),
        T::Rg8Unorm => (5, 2),
        T::Rg8Snorm => (6, 2),
        T::Rg8Uint => (7, 2),
        T::Rg8Sint => (8, 2),
        T::Rgba8Unorm => (9, 4),
        T::Rgba8UnormSrgb => (10, 4),
        T::Rgba8Snorm => (11, 4),
        T::Rgba8Uint => (12, 4),
        T::Rgba8Sint => (13, 4),
        T::Bgra8Unorm => (14, 4),
        T::Bgra8UnormSrgb => (15, 4),
        T::R16Uint => (16, 2),
        T::R16Sint => (17, 2),
        T::R16Float => (18, 2),
        T::R16Unorm => (19, 2),
        T::R16Snorm => (20, 2),
        T::Rg16Uint => (21, 4),
        T::Rg16Sint => (22, 4),
        T::Rg16Float => (23, 4),
        T::Rg16Unorm => (24, 4),
        T::Rg16Snorm => (25, 4),
        T::Rgba16Uint => (26, 8),
        T::Rgba16Sint => (27, 8),
        T::Rgba16Float => (28, 8),
        T::Rgba16Unorm => (29, 8),
        T::Rgba16Snorm => (30, 8),
        T::R32Uint => (31, 4),
        T::R32Sint => (32, 4),
        T::R32Float => (33, 4),
        T::Rg32Uint => (34, 8),
        T::Rg32Sint => (35, 8),
        T::Rg32Float => (36, 8),
        T::Rgba32Uint => (37, 16),
        T::Rgba32Sint => (38, 16),
        T::Rgba32Float => (39, 16),
        T::Rgb10a2Unorm => (40, 4),
        T::Rgb10a2Uint => (41, 4),
        T::Rg11b10Ufloat => (42, 4),
        T::Rgb9e5Ufloat => (43, 4),
        _ => return None,
    })
}

/// [`format_code`] of a buffer copy of the texels of a storage image of the format `info` (see `formats::storage_codec_name`).
pub fn mirror_code(info: &FormatInfo) -> Option<(u32, u32)> {
    Some(match crate::formats::storage_codec_name(info) {
        "rgb10a2uint" => (41, 4),
        "r16unorm" => (19, 2),
        "r16snorm" => (20, 2),
        "rg16unorm" => (24, 4),
        "rg16snorm" => (25, 4),
        "rgba16unorm" => (29, 8),
        "rgba16snorm" => (30, 8),
        _ => return format_code(info.gpu),
    })
}

/// How the texels of an image get into the buffer.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Copying {
    Raw,
    /// A depth or stencil plane: through the shaders of the transfers, in the plane's own bytes.
    Plane(Plane),
    /// A block-compressed texture: decoded by the shader's own loads, into four floats a texel.
    Decoded,
}

/// The texels of one aspect of an image in the buffer.
#[derive(Clone)]
pub struct Mirror {
    pub image: Arc<Image>,
    pub textures: Vec<TextureId>,
    /// (word of the first texel, row pitch in bytes) of each level.
    pub levels: Vec<(u32, u32)>,
    /// The format code the bytes hold when the view does not say (depth, stencil, decoded), and their texel bytes.
    pub own_code: Option<u32>,
    pub bytes: u32,
    copying: Copying,
    aspect: VkImageAspectFlags,
    dirty: bool,
    first_byte: u64,
    span: u64,
}

/// The texel buffer of a device.
#[derive(Default)]
pub struct Store {
    pub buffer: Option<(BufferId, u64)>,
    next: u64,
    mirrors: HashMap<(u64, VkImageAspectFlags), Mirror>,
    /// What each mirrored texel buffer view was last copied from: the version of its buffer, and where it is.
    pub texels: HashMap<(u64, u64, VkFormat), (u64, u32, u32)>,
    /// Bumped when what the mirrors hold changes: a table that names them is good while this stands.
    pub epoch: u64,
    /// Bumped when the buffer starts over ([`Store::make_room`]): the places of the mirrors (and of the texel buffers' copies) taken
    /// before are void, those a table being filled took among them too.
    pub restarts: u64,
}

impl Store {
    pub fn take_writes(&mut self) {
        let (textures, unknown) = gpu::write_log::take();
        if unknown {
            self.mirrors.values_mut().for_each(|m| m.dirty = true);
        } else if !textures.is_empty() {
            for m in self.mirrors.values_mut() {
                if m.textures.iter().any(|t| textures.contains(t)) {
                    m.dirty = true;
                }
            }
        }
    }

    /// Room for `bytes`, in a buffer it grows; `None`: more than a storage binding holds.
    fn room(&mut self, dev: &Arc<Device>, stream: &mut CommandStream, bytes: u64) -> Option<u64> {
        let limit = dev.adapter.limits().max_storage_buffer_binding_size.min(dev.adapter.limits().max_buffer_size) & !255;
        let at = self.next.next_multiple_of(256);
        if at + bytes > limit {
            return None;
        }
        let have = self.buffer.map_or(0, |b| b.1);
        if at + bytes > have {
            let size = (at + bytes).max(have * 2).max(FIRST_BYTES).min(limit);
            let new = dev.adapter.create_buffer(&BufferDesc { label: "vk bindless texels".into(), size, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST });
            if let Some((old, used)) = self.buffer {
                stream.command(Command::CopyBufferToBuffer { src: old, src_offset: 0, dst: new, dst_offset: 0, size: used.min(self.next) });
                stream.release_after_submit(Resource::Buffer(old));
            }
            self.buffer = Some((new, size));
            self.epoch += 1;
        }
        self.next = at + bytes;
        Some(at)
    }

    /// The buffer exists, whatever is in it.
    pub fn buffer_or_new(&mut self, dev: &Arc<Device>, stream: &mut CommandStream) -> (BufferId, u64) {
        if self.buffer.is_none() {
            let _ = self.room(dev, stream, 4);
        }
        self.buffer.unwrap_or_else(|| {
            let id = dev.adapter.create_buffer(&BufferDesc { label: "vk bindless texels".into(), size: 256, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST });
            self.buffer = Some((id, 256));
            (id, 256)
        })
    }

    /// Whether the buffer would grow for `bytes` more while at least half of what it holds is the texels of images that are gone (the
    /// mirrors are all that holds them): starting the buffer over then keeps it at the size the images in use need, and lets the
    /// images go (a run of tests on one device would otherwise grow it to the most a binding holds, and keep every image ever read).
    fn mostly_gone(&self, bytes: u64) -> bool {
        let have = self.buffer.map_or(0, |b| b.1);
        if self.next.next_multiple_of(256) + bytes <= have {
            return false;
        }
        let gone: u64 = self.mirrors.values().filter(|m| Arc::strong_count(&m.image) == 1).map(|m| m.span).sum();
        gone > 0 && gone * 2 >= self.next
    }

    /// Forgets the mirrors of the images that no longer exist, and starts the buffer over when the next image does not fit.
    fn make_room(&mut self, keep: &[(u64, VkImageAspectFlags)]) {
        self.mirrors.retain(|k, _| keep.contains(k));
        let mut order: Vec<(u64, u64)> = self.mirrors.values().map(|m| (m.first_byte, m.span)).collect();
        order.sort_unstable();
        // (The kept mirrors are copied again, from the start: every one of them is dirty.)
        self.next = 0;
        self.restarts += 1;
        self.texels.clear();
        for m in self.mirrors.values_mut() {
            m.dirty = true;
            m.levels.clear();
        }
        self.epoch += 1;
    }

    /// The mirror of the view's aspect, up to date (the texels are copied on `stream`; the open pass ends when they are).
    /// `keep` are the images the draw reads so far, which stay when the rest make room.
    pub fn mirror(&mut self, dev: &Arc<Device>, stream: &mut CommandStream, view: &Arc<ImageView>, keep: &mut Vec<(u64, VkImageAspectFlags)>) -> Option<Mirror> {
        // (A view across the textures of an image of several reads the whole image's texels.)
        let img = view.parts_of.as_ref().map_or_else(|| view.target().clone(), |p| p.0.clone());
        let textures: Vec<TextureId> = if img.parts.is_empty() { vec![img.tex()?] } else { img.parts.iter().map(|p| p.tex()).collect::<Option<_>>()? };
        let aspect = view.aspect_mask & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT | VK_IMAGE_ASPECT_COLOR_BIT);
        let key = (img.id, aspect);
        keep.push(key);
        self.take_writes();
        let up_to_date = self.mirrors.get(&key).is_some_and(|m| !m.dirty && !m.levels.is_empty() && m.textures == textures);
        if !up_to_date {
            self.copy_image(dev, stream, &img, textures, aspect, key, keep)?;
        }
        self.mirrors.get(&key).cloned()
    }

    #[allow(clippy::too_many_arguments)]
    fn copy_image(&mut self, dev: &Arc<Device>, stream: &mut CommandStream, img: &Arc<Image>, textures: Vec<TextureId>, aspect: VkImageAspectFlags, key: (u64, VkImageAspectFlags), keep: &[(u64, VkImageAspectFlags)]) -> Option<()> {
        let info: &FormatInfo = &img.info;
        let (copying, own_code, bytes) = if aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) != 0 {
            let plane = crate::transfer::plane_of(img, aspect)?;
            let code = match plane {
                Plane::Stencil => 47,
                Plane::Depth16 => 45,
                Plane::Depth24 => 46,
                _ => 44,
            };
            (Copying::Plane(plane), Some(code), plane.bytes())
        } else if let Some((_, b)) = format_code(info.gpu) {
            (Copying::Raw, None, b)
        } else if info.gpu.is_compressed() {
            (Copying::Decoded, Some(39), 16)
        } else {
            diag(&format!("an image in the format {} cannot be read by hand; it reads as unbound", info.gpu.as_str()));
            return None;
        };
        let is_3d = img.image_type == VK_IMAGE_TYPE_3D;
        let layers = img.array_layers * img.samples;
        let shape: Vec<(u32, u32, u32, u32)> = (0..img.mip_levels)
            .map(|lv| {
                let (w, h, d) = img.mip_extent(lv);
                let h = if img.image_type == VK_IMAGE_TYPE_1D { 1 } else { h };
                let pitch = (w * bytes).next_multiple_of(256);
                (w, h, if is_3d { d } else { layers }, pitch)
            })
            .collect();
        let span: u64 = shape.iter().map(|&(_, h, n, p)| (u64::from(h) * u64::from(n) * u64::from(p)).next_multiple_of(256)).sum();
        // A mirror that was copied before keeps its place (unless the buffer started over).
        let first_byte = match self.mirrors.get(&key).filter(|m| !m.levels.is_empty() && m.span == span) {
            Some(m) => m.first_byte,
            None => match Some(()).filter(|()| !self.mostly_gone(span)).and_then(|()| self.room(dev, stream, span)) {
                Some(at) => at,
                None => {
                    self.make_room(keep);
                    match self.room(dev, stream, span) {
                        Some(at) => at,
                        None => {
                            diag(&format!("the {span} bytes of an image read by hand do not fit a storage binding; it reads as unbound"));
                            return None;
                        }
                    }
                }
            },
        };
        let (buffer, _) = self.buffer?;
        let mut at = first_byte;
        let mut levels = Vec::with_capacity(shape.len());
        stream.end_pass();
        for (lv, &(w, h, n, pitch)) in shape.iter().enumerate() {
            levels.push(((at / 4) as u32, pitch));
            let lv = lv as u32;
            // (The textures of an image of several hold its layers one after the other.)
            let whole = [img.clone()];
            let pieces: &[Arc<Image>] = if img.parts.is_empty() { &whole } else { &img.parts };
            let mut first_layer = 0u64;
            for (k, part) in pieces.iter().enumerate() {
                let part_layers = if is_3d { n } else { part.array_layers * part.samples };
                let part_at = at + first_layer * u64::from(h) * u64::from(pitch);
                first_layer += u64::from(part_layers);
                match copying {
                    Copying::Raw => stream.command(Command::CopyTextureToBuffer {
                        src: gpu::TextureCopy { texture: textures[k], mip_level: lv, origin: gpu::Origin3d { x: 0, y: 0, z: 0 }, aspect: TextureAspect::All },
                        dst: gpu::BufferCopy { buffer, offset: part_at, bytes_per_row: pitch, rows_per_image: h },
                        size: Extent3d { width: w, height: h, depth_or_array_layers: part_layers },
                    }),
                    Copying::Plane(plane) => {
                        let copy = VkBufferImageCopy {
                            bufferOffset: part_at,
                            bufferRowLength: pitch / bytes,
                            bufferImageHeight: h,
                            imageSubresource: VkImageSubresourceLayers { aspectMask: aspect, mipLevel: lv, baseArrayLayer: 0, layerCount: part.array_layers },
                            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
                            imageExtent: VkExtent3D { width: w, height: h, depth: if is_3d { n } else { 1 } },
                        };
                        crate::transfer::read_plane(dev, stream, part, plane, &copy, buffer);
                    }
                    Copying::Decoded => decode_level(dev, stream, part, lv, is_3d, (w, h, part_layers), pitch, buffer, part_at),
                }
            }
            at += (u64::from(h) * u64::from(n) * u64::from(pitch)).next_multiple_of(256);
        }
        self.epoch += 1;
        self.mirrors.insert(key, Mirror { image: img.clone(), textures, levels, own_code, bytes, copying, aspect, dirty: false, first_byte, span });
        Some(())
    }

    /// The place of the texels of a texel buffer's mirror, whose texture is `texture` (one level of `rows` rows); copied when `version`
    /// has moved on. Word of the first texel and row pitch.
    #[allow(clippy::too_many_arguments)]
    pub fn mirror_texels(&mut self, dev: &Arc<Device>, stream: &mut CommandStream, id: (u64, u64, VkFormat), version: u64, texture: TextureId, width: u32, rows: u32, bytes: u32) -> Option<(u32, u32)> {
        let pitch = (width * bytes).next_multiple_of(256);
        if let Some(&(v, word, p)) = self.texels.get(&id) {
            if v == version {
                return Some((word, p));
            }
        }
        let at = match self.texels.get(&id) {
            Some(&(_, word, _)) => u64::from(word) * 4,
            None => self.room(dev, stream, u64::from(pitch) * u64::from(rows))?,
        };
        let (buffer, _) = self.buffer?;
        stream.end_pass();
        stream.command(Command::CopyTextureToBuffer {
            src: gpu::TextureCopy { texture, mip_level: 0, origin: gpu::Origin3d { x: 0, y: 0, z: 0 }, aspect: TextureAspect::All },
            dst: gpu::BufferCopy { buffer, offset: at, bytes_per_row: pitch, rows_per_image: rows },
            size: Extent3d { width, height: rows, depth_or_array_layers: 1 },
        });
        self.epoch += 1;
        let word = (at / 4) as u32;
        self.texels.insert(id, (version, word, pitch));
        Some((word, pitch))
    }
}

/// The module that decodes a compressed texture: four floats a texel, with the row pitch of the mirror.
const DECODE_WGSL: &str = "
@group(0) @binding(0) var t: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
struct P { at: u32, stride: u32, layer_stride: u32, count: u32, w: u32, h: u32, lv: i32, pad: u32 }
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(8, 8, 1) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x >= p.w || g.y >= p.h || g.z >= p.count) { return; }
  o[p.at + g.z * p.layer_stride + g.y * p.stride + g.x] = textureLoad(t, vec2<u32>(g.xy), i32(g.z), p.lv);
}
";

#[allow(clippy::too_many_arguments)]
fn decode_level(dev: &Arc<Device>, stream: &mut CommandStream, img: &Arc<Image>, lv: u32, is_3d: bool, (w, h, n): (u32, u32, u32), pitch: u32, buffer: BufferId, at: u64) {
    use gpu::{BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType, ComputePipelineDesc, PipelineLayoutId, ProgrammableStage, SampleType, ShaderModuleDesc, ShaderModuleId, TextureViewDesc, ViewDimension};
    if is_3d {
        diag("a compressed 3D image read by hand reads as unbound");
        return;
    }
    let module = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk bindless decode".into(), wgsl: DECODE_WGSL.to_string() });
    let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: gpu::shader_stage::COMPUTE, ty };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                entry(0, BindingType::Texture { sample_type: SampleType::UnfilterableFloat, view_dimension: ViewDimension::D2Array, multisampled: false }),
                entry(1, BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 16 }),
                entry(2, BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 32 }),
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = ComputePipelineDesc { label: "vk bindless decode".into(), layout: PipelineLayoutId(0), compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() } };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    let Some(view) = img.gpu_view(TextureViewDesc {
        format: None,
        dimension: Some(ViewDimension::D2Array),
        aspect: TextureAspect::All,
        base_mip_level: 0,
        mip_level_count: Some(img.mip_levels),
        base_array_layer: 0,
        array_layer_count: Some(img.array_layers),
    }) else {
        return;
    };
    let stride = pitch / 16;
    let words: [u32; 8] = [(at / 16) as u32, stride, stride * h, n, w, h, lv as i32 as u32, 0];
    let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    let (ub, uo) = stream.stage(&bytes, 256);
    let group = dev.adapter.create_bind_group(&BindGroupDesc {
        layout: bgl.id(),
        entries: vec![
            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(view) },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer, offset: 0, size: None } },
            BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: ub, offset: uo, size: Some(32) } },
        ],
    });
    stream.release_after_submit(Resource::BindGroup(group));
    stream.begin_compute_pass();
    stream.pass_command(Command::SetComputePipeline(pipeline.id()));
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Dispatch { x: w.div_ceil(8), y: h.div_ceil(8), z: n });
    stream.end_pass();
}
