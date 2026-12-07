//! Scaled formats read as integers.
//!
//! The texture of a scaled format (`USCALED`, `SSCALED`) holds its whole numbers as floats, which is what a shader that samples
//! the image as floats reads. The Vulkan CTS declares the sampled type of such an image as an integer one (the class of the
//! (u)int format its framework maps a scaled format to), and WebGPU cannot read a float texture as integers: a draw or
//! dispatch whose layout wants an integer texture of a view of a scaled image reads a copy of it converted to one
//! (`Rgba32Sint` / `Rgba32Uint`), made by a compute pass before it (see `Exec::plan_scaled_ints`).

use std::collections::HashMap;
use std::sync::Arc;

use gpu::shader_stage;
use gpu::{
    texture_usage, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindGroupLayoutRef, BindingResource, BindingType,
    Command, CommandStream, ComputePipelineDesc, ComputePipelineRef, Extent3d, ModuleRef, PipelineLayoutId, ProgrammableStage, Resource, SampleType,
    ShaderModuleDesc, ShaderModuleId, StorageTextureAccess, TextureAspect, TextureDesc, TextureDimension, TextureFormat, TextureViewDesc,
    TextureViewId, ViewDimension,
};
use vk_types::*;

use crate::device::Device;
use crate::resource::ImageView;
use crate::util::lock;

struct Conversion {
    pipeline: ComputePipelineRef,
    bgl: BindGroupLayoutRef,
}

#[derive(Default)]
pub struct ScaledCache {
    /// By whether the image is 3D and the integers are signed.
    pipelines: HashMap<(bool, bool), Arc<Conversion>>,
}

fn wgsl(d3: bool, signed: bool) -> String {
    let (int, store) = if signed { ("i32", "rgba32sint") } else { ("u32", "rgba32uint") };
    if d3 {
        format!(
            "@group(0) @binding(0) var src: texture_3d<f32>;
@group(0) @binding(1) var dst: texture_storage_3d<{store}, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let d = textureDimensions(src);
    if (any(id >= d)) {{ return; }}
    let v = textureLoad(src, vec3<i32>(id), 0);
    textureStore(dst, vec3<i32>(id), vec4<{int}>(round(v)));
}}
"
        )
    } else {
        format!(
            "@group(0) @binding(0) var src: texture_2d_array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d_array<{store}, write>;
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let d = textureDimensions(src);
    if (id.x >= d.x || id.y >= d.y) {{ return; }}
    let v = textureLoad(src, vec2<i32>(id.xy), i32(id.z), 0);
    textureStore(dst, vec2<i32>(id.xy), i32(id.z), vec4<{int}>(round(v)));
}}
"
        )
    }
}

fn conversion(dev: &Device, d3: bool, signed: bool) -> Arc<Conversion> {
    let mut c = lock(&dev.scaled);
    if let Some(p) = c.pipelines.get(&(d3, signed)) {
        return p.clone();
    }
    let module: ModuleRef = dev.cache.shader_module(&dev.adapter, &ShaderModuleDesc { label: "vk scaled integers".into(), wgsl: wgsl(d3, signed) });
    let dimension = if d3 { ViewDimension::D3 } else { ViewDimension::D2Array };
    let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty };
    let bgl = dev.cache.bind_group_layout(
        &dev.adapter,
        &BindGroupLayoutDesc {
            entries: vec![
                entry(0, BindingType::Texture { sample_type: SampleType::UnfilterableFloat, view_dimension: dimension, multisampled: false }),
                entry(
                    1,
                    BindingType::StorageTexture {
                        access: StorageTextureAccess::WriteOnly,
                        format: if signed { TextureFormat::Rgba32Sint } else { TextureFormat::Rgba32Uint },
                        view_dimension: dimension,
                    },
                ),
            ],
        },
    );
    let layout = dev.cache.pipeline_layout(&dev.adapter, std::slice::from_ref(&bgl));
    let desc = ComputePipelineDesc {
        label: "vk scaled integers".into(),
        layout: PipelineLayoutId(0),
        compute: ProgrammableStage { module: ShaderModuleId(0), entry_point: "main".into() },
    };
    let pipeline = dev.cache.compute_pipeline(&dev.adapter, &desc, &layout, &module);
    let p = Arc::new(Conversion { pipeline, bgl });
    c.pipelines.insert((d3, signed), p.clone());
    p
}

impl ImageView {
    /// A texture of the whole numbers of the view (a view of a scaled format: its mip levels and layers), as signed or unsigned
    /// integers, in a view of dimension `dimension`. The conversion is recorded on `stream` (outside a pass) and the texture is
    /// released after the submission.
    pub fn scaled_ints(&self, stream: &mut CommandStream, dimension: ViewDimension, signed: bool) -> Option<TextureViewId> {
        let img = self.target();
        if img.samples > 1 || !self.planes.is_empty() {
            return None;
        }
        img.tex()?;
        let dev = &img.dev;
        let a = &dev.adapter;
        let d3 = img.image_type == VK_IMAGE_TYPE_3D;
        let (w, h, d) = img.mip_extent(self.base_mip);
        let layers = if d3 { d } else { self.layer_count };
        let format = if signed { TextureFormat::Rgba32Sint } else { TextureFormat::Rgba32Uint };
        let tex = a.create_texture(&TextureDesc {
            label: "vk scaled integers",
            size: Extent3d { width: w, height: h, depth_or_array_layers: layers },
            mip_level_count: self.mip_count,
            sample_count: 1,
            dimension: if d3 { TextureDimension::D3 } else { TextureDimension::D2 },
            format,
            usage: texture_usage::STORAGE_BINDING | texture_usage::TEXTURE_BINDING,
            view_formats: Vec::new(),
        });
        let pipe = conversion(dev, d3, signed);
        let level_dimension = if d3 { ViewDimension::D3 } else { ViewDimension::D2Array };
        for m in 0..self.mip_count {
            let (mw, mh, md) = (w >> m, h >> m, d >> m);
            let (mw, mh, md) = (mw.max(1), mh.max(1), md.max(1));
            let Some(src) = img.gpu_view(TextureViewDesc {
                format: None,
                dimension: Some(level_dimension),
                aspect: TextureAspect::All,
                base_mip_level: self.base_mip + m,
                mip_level_count: Some(1),
                base_array_layer: if d3 { 0 } else { self.base_layer },
                array_layer_count: Some(if d3 { 1 } else { layers }),
            }) else {
                continue;
            };
            let dst = a.create_texture_view(
                tex,
                &TextureViewDesc {
                    format: None,
                    dimension: Some(level_dimension),
                    aspect: TextureAspect::All,
                    base_mip_level: m,
                    mip_level_count: Some(1),
                    base_array_layer: 0,
                    array_layer_count: Some(if d3 { 1 } else { layers }),
                },
            );
            let group = a.create_bind_group(&BindGroupDesc {
                layout: pipe.bgl.id(),
                entries: vec![
                    BindGroupEntry { binding: 0, resource: BindingResource::TextureView(src) },
                    BindGroupEntry { binding: 1, resource: BindingResource::TextureView(dst) },
                ],
            });
            stream.release_after_submit(Resource::BindGroup(group));
            stream.release_after_submit(Resource::TextureView(dst));
            stream.begin_compute_pass();
            stream.pass_command(Command::SetComputePipeline(pipe.pipeline.id()));
            stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
            stream.pass_command(if d3 {
                Command::Dispatch { x: mw.div_ceil(4), y: mh.div_ceil(4), z: md.div_ceil(4) }
            } else {
                Command::Dispatch { x: mw.div_ceil(8), y: mh.div_ceil(8), z: layers }
            });
            stream.end_pass();
        }
        let view = a.create_texture_view(
            tex,
            &TextureViewDesc {
                format: None,
                dimension: Some(dimension),
                aspect: TextureAspect::All,
                base_mip_level: 0,
                mip_level_count: Some(self.mip_count),
                base_array_layer: 0,
                array_layer_count: Some(if d3 { 1 } else { layers }),
            },
        );
        stream.release_after_submit(Resource::TextureView(view));
        stream.release_after_submit(Resource::Texture(tex));
        Some(view)
    }
}
