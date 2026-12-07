//! Encoders of descriptors (field order = wire order; the JS decoders in `gpu-decode.mjs` mirror it).

use super::WireWriter;
use crate::*;

/// `BufferDesc`: `label:str size:u64 usage`.
pub fn encode_buffer_desc(w: &mut WireWriter, d: &BufferDesc) {
    w.str(d.label);
    w.u64(d.size);
    w.u32(d.usage);
}

/// `TextureDesc`: `label:str width height depth_or_layers mips samples dimension format usage view_formats:list`.
pub fn encode_texture_desc(w: &mut WireWriter, d: &TextureDesc) {
    w.str(d.label);
    w.u32(d.size.width);
    w.u32(d.size.height);
    w.u32(d.size.depth_or_array_layers);
    w.u32(d.mip_level_count);
    w.u32(d.sample_count);
    w.en(d.dimension);
    w.en(d.format);
    w.u32(d.usage);
    w.list(&d.view_formats, |w, f| w.en(*f));
}

/// `TextureViewDesc`: `texture opt<format> opt<dimension> aspect base_mip opt<mip_count> base_layer opt<layer_count>`.
pub fn encode_texture_view_desc(w: &mut WireWriter, texture: TextureId, d: &TextureViewDesc) {
    w.u32(texture.0);
    w.opt(d.format, |w, v| w.en(v));
    w.opt(d.dimension, |w, v| w.en(v));
    w.en(d.aspect);
    w.u32(d.base_mip_level);
    w.opt_u32(d.mip_level_count);
    w.u32(d.base_array_layer);
    w.opt_u32(d.array_layer_count);
}

/// `SamplerDesc`: `u v w (address) mag min mipmap (filter) lod_min:f32 lod_max:f32 opt<compare> max_anisotropy`.
pub fn encode_sampler_desc(w: &mut WireWriter, d: &SamplerDesc) {
    w.en(d.address_mode_u);
    w.en(d.address_mode_v);
    w.en(d.address_mode_w);
    w.en(d.mag_filter);
    w.en(d.min_filter);
    w.en(d.mipmap_filter);
    w.f32(d.lod_min_clamp);
    w.f32(d.lod_max_clamp);
    w.opt(d.compare, |w, v| w.en(v));
    w.u32(d.max_anisotropy as u32);
}

/// `ShaderModuleDesc`: `label:str wgsl:str`.
pub fn encode_shader_module_desc(w: &mut WireWriter, d: &ShaderModuleDesc) {
    w.str(&d.label);
    w.str(&d.wgsl);
}

/// `BindGroupLayoutDesc`: list of `binding visibility tag fields`; tag 0 buffer (`type has_dynamic_offset
/// min_binding_size:u64`), 1 sampler (`type`), 2 texture (`sample_type view_dimension multisampled`),
/// 3 storage texture (`access format view_dimension`).
pub fn encode_bind_group_layout_desc(w: &mut WireWriter, d: &BindGroupLayoutDesc) {
    w.list(&d.entries, |w, e| {
        w.u32(e.binding);
        w.u32(e.visibility);
        match e.ty {
            BindingType::Buffer { ty, has_dynamic_offset, min_binding_size } => {
                w.u32(0);
                w.en(ty);
                w.bool(has_dynamic_offset);
                w.u64(min_binding_size);
            }
            BindingType::Sampler(ty) => {
                w.u32(1);
                w.en(ty);
            }
            BindingType::Texture { sample_type, view_dimension, multisampled } => {
                w.u32(2);
                w.en(sample_type);
                w.en(view_dimension);
                w.bool(multisampled);
            }
            BindingType::StorageTexture { access, format, view_dimension } => {
                w.u32(3);
                w.en(access);
                w.en(format);
                w.en(view_dimension);
            }
        }
    });
}

/// `PipelineLayoutDesc`: list of bind group layout ids.
pub fn encode_pipeline_layout_desc(w: &mut WireWriter, d: &PipelineLayoutDesc) {
    w.list(&d.bind_group_layouts, |w, l| w.u32(l.0));
}

fn stage(w: &mut WireWriter, s: &ProgrammableStage) {
    w.u32(s.module.0);
    w.str(&s.entry_point);
}

fn stencil_face(w: &mut WireWriter, f: &StencilFaceState) {
    w.en(f.compare);
    w.en(f.fail_op);
    w.en(f.depth_fail_op);
    w.en(f.pass_op);
}

fn blend_component(w: &mut WireWriter, c: &BlendComponent) {
    w.en(c.operation);
    w.en(c.src_factor);
    w.en(c.dst_factor);
}

/// `RenderPipelineDesc`: `label:str layout vertex:stage vertex_buffers:list fragment:opt<stage>
/// targets:list<opt<target>> primitive opt<depth_stencil> multisample`.
///
/// - stage: `module entry:str`
/// - vertex buffer: `array_stride:u64 step_instance attributes:list<format offset:u64 shader_location>`
/// - target: `format opt<blend> write_mask`; blend: `color alpha`, each `operation src dst`
/// - primitive: `topology opt<strip_index_format> front_ccw cull_mode unclipped_depth`
/// - depth stencil: `format depth_write compare front back (compare fail depth_fail pass) read_mask write_mask
///   bias:i32 slope:f32 clamp:f32`
/// - multisample: `count mask alpha_to_coverage`
pub fn encode_render_pipeline_desc(w: &mut WireWriter, d: &RenderPipelineDesc) {
    w.str(&d.label);
    w.u32(d.layout.0);
    stage(w, &d.vertex);
    w.list(&d.vertex_buffers, |w, b| {
        w.u64(b.array_stride);
        w.bool(b.step_instance);
        w.list(&b.attributes, |w, a| {
            w.en(a.format);
            w.u64(a.offset);
            w.u32(a.shader_location);
        });
    });
    w.opt(d.fragment.as_ref(), stage);
    w.list(&d.targets, |w, t| {
        w.opt(t.as_ref(), |w, t| {
            w.en(t.format);
            w.opt(t.blend, |w, b| {
                blend_component(w, &b.color);
                blend_component(w, &b.alpha);
            });
            w.u32(t.write_mask);
        });
    });
    let p = &d.primitive;
    w.en(p.topology);
    w.opt(p.strip_index_format, |w, v| w.en(v));
    w.bool(p.front_ccw);
    w.en(p.cull_mode);
    w.bool(p.unclipped_depth);
    w.opt(d.depth_stencil.as_ref(), |w, s| {
        w.en(s.format);
        w.bool(s.depth_write_enabled);
        w.en(s.depth_compare);
        stencil_face(w, &s.stencil_front);
        stencil_face(w, &s.stencil_back);
        w.u32(s.stencil_read_mask);
        w.u32(s.stencil_write_mask);
        w.i32(s.depth_bias);
        w.f32(s.depth_bias_slope_scale);
        w.f32(s.depth_bias_clamp);
    });
    w.u32(d.multisample.count);
    w.u32(d.multisample.mask);
    w.bool(d.multisample.alpha_to_coverage_enabled);
}

/// `ComputePipelineDesc`: `label:str layout compute:stage`.
pub fn encode_compute_pipeline_desc(w: &mut WireWriter, d: &ComputePipelineDesc) {
    w.str(&d.label);
    w.u32(d.layout.0);
    stage(w, &d.compute);
}

/// `BindGroupDesc`: `layout entries:list<binding tag fields>`; tag 0 buffer (`buffer offset:u64 opt<size:u64>`),
/// 1 sampler (`id`), 2 texture view (`id`).
pub fn encode_bind_group_desc(w: &mut WireWriter, d: &BindGroupDesc) {
    w.u32(d.layout.0);
    w.list(&d.entries, |w, e| {
        w.u32(e.binding);
        match e.resource {
            BindingResource::Buffer { buffer, offset, size } => {
                w.u32(0);
                w.u32(buffer.0);
                w.u64(offset);
                w.opt_u64(size);
            }
            BindingResource::Sampler(s) => {
                w.u32(1);
                w.u32(s.0);
            }
            BindingResource::TextureView(v) => {
                w.u32(2);
                w.u32(v.0);
            }
        }
    });
}

/// `QuerySetDesc`: `label:str kind count`.
pub fn encode_query_set_desc(w: &mut WireWriter, d: &QuerySetDesc) {
    w.str(d.label);
    w.en(d.kind);
    w.u32(d.count);
}

/// `ReadSource`: tag 0 buffer (`buffer offset:u64 size:u64`), tag 1 texture (`texture mip x y z width height depth
/// aspect bytes_per_texel`).
pub fn encode_read_source(w: &mut WireWriter, s: &ReadSource) {
    match *s {
        ReadSource::Buffer { buffer, offset, size } => {
            w.u32(0);
            w.u32(buffer.0);
            w.u64(offset);
            w.u64(size);
        }
        ReadSource::Texture { texture, mip_level, origin, size, aspect, bytes_per_texel } => {
            w.u32(1);
            w.u32(texture.0);
            w.u32(mip_level);
            w.u32(origin.x);
            w.u32(origin.y);
            w.u32(origin.z);
            w.u32(size.width);
            w.u32(size.height);
            w.u32(size.depth_or_array_layers);
            w.en(aspect);
            w.u32(bytes_per_texel);
        }
    }
}
