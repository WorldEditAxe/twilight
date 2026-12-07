//! Object creation: `gpu` descriptors to `webgpu.h` descriptors. Methods of [`Inner`] (the main lock is held).

use std::collections::HashMap;
use std::ptr::{null, null_mut};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use gpu::*;

use crate::convert::*;
use crate::ffi::*;
use crate::tables::{Inner, Pipe};

/// `TWILIGHT_RESOURCE_LOG=1`: every 5 s a line on stderr with the buffers and textures created in that time, by kind and label
/// (count, bytes). Creating and destroying GPU memory costs milliseconds on some drivers (NVIDIA's: video memory allocation and
/// mapping are kernel calls), so a program that makes a buffer per draw or per upload shows up here.
struct ResourceLog {
    since: Instant,
    by: HashMap<(&'static str, &'static str), (u64, u64)>,
}

fn resource_log() -> Option<&'static Mutex<ResourceLog>> {
    static LOG: OnceLock<Option<Mutex<ResourceLog>>> = OnceLock::new();
    LOG.get_or_init(|| {
        std::env::var_os("TWILIGHT_RESOURCE_LOG")
            .is_some_and(|v| !v.is_empty() && v != "0")
            .then(|| Mutex::new(ResourceLog { since: Instant::now(), by: HashMap::new() }))
    })
    .as_ref()
}

/// Records the value of something that goes up and down (the window's maximum is reported).
pub(crate) fn note_gauge(label: &'static str, value: u64) {
    note_resource("gauge", label, value);
}

/// Counts an event (a submission, a readback, a queue write ...) in the same table.
pub(crate) fn note_event(label: &'static str) {
    note_resource("event", label, 0);
}

pub(crate) fn note_resource(kind: &'static str, label: &'static str, bytes: u64) {
    let Some(log) = resource_log() else { return };
    let Ok(mut l) = log.lock() else { return };
    let e = l.by.entry((kind, label)).or_default();
    e.0 += 1;
    // (A gauge keeps the highest value of the window.)
    e.1 = if kind == "gauge" { e.1.max(bytes) } else { e.1 + bytes };
    if l.since.elapsed() >= Duration::from_secs(5) {
        let mut rows: Vec<_> = l.by.drain().collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r.1 .0));
        let secs = l.since.elapsed().as_secs_f64();
        l.since = Instant::now();
        let text: Vec<String> = rows
            .iter()
            .take(12)
            .map(|((k, name), (n, b))| match *k {
                "gauge" => format!("max {name} {b}"),
                _ => format!("{k} '{name}' {n} x {:.1} MB", *b as f64 / 1048576.0),
            })
            .collect();
        eprintln!("Twilight resources ({secs:.1} s): {}", text.join("; "));
    }
}

impl Inner {
    /// Reports use of an unknown handle (an object our side could not create): the call is skipped.
    pub fn bad_handle(&self, what: &str) {
        self.shared.push_error(format!("gpu-dawn: {what}"));
    }

    #[cfg_attr(not(feature = "browser"), allow(dead_code))] // (the desktop adapter goes through `oom::create_robust`)
    pub fn create_buffer(&mut self, d: &BufferDesc) -> BufferId {
        let p = self.make_buffer(d);
        self.keep_buffer(d, p)
    }

    /// The buffer of `d` (an error object when WebGPU could not make it).
    pub(crate) fn make_buffer(&mut self, d: &BufferDesc) -> WGPUBuffer {
        note_resource("buffer", d.label, d.size);
        let mut desc: WGPUBufferDescriptor = zeroed();
        desc.label = sv(d.label);
        desc.usage = d.usage as WGPUBufferUsage;
        desc.size = d.size;
        // SAFETY: the device is live (main lock held); `desc` outlives the call.
        unsafe { wgpuDeviceCreateBuffer(self.device, &desc) }
    }

    /// Puts a buffer made by [`Inner::make_buffer`] in the table.
    pub(crate) fn keep_buffer(&mut self, d: &BufferDesc, p: WGPUBuffer) -> BufferId {
        let id = BufferId(self.tables.buffers.insert(p));
        #[cfg(not(feature = "browser"))]
        crate::profile::note_buffer_label(id, d.label);
        #[cfg(feature = "browser")]
        let _ = d;
        id
    }

    #[cfg_attr(not(feature = "browser"), allow(dead_code))]
    pub fn create_texture(&mut self, d: &TextureDesc) -> TextureId {
        let p = self.make_texture(d);
        TextureId(self.tables.textures.insert(p))
    }

    /// The texture of `d` (an error object when WebGPU could not make it).
    pub(crate) fn make_texture(&mut self, d: &TextureDesc) -> WGPUTexture {
        note_resource("texture", d.label, u64::from(d.size.width) * u64::from(d.size.height) * u64::from(d.size.depth_or_array_layers));
        let view_formats: Vec<WGPUTextureFormat> = d.view_formats.iter().map(|f| texture_format(*f)).collect();
        let mut desc: WGPUTextureDescriptor = zeroed();
        desc.label = sv(d.label);
        desc.usage = d.usage as WGPUTextureUsage;
        desc.dimension = texture_dimension(d.dimension);
        desc.size = extent(d.size);
        desc.format = texture_format(d.format);
        desc.mipLevelCount = d.mip_level_count;
        desc.sampleCount = d.sample_count;
        desc.viewFormatCount = view_formats.len();
        desc.viewFormats = if view_formats.is_empty() { null() } else { view_formats.as_ptr() };
        // SAFETY: the device is live; `desc` and `view_formats` outlive the call.
        unsafe { wgpuDeviceCreateTexture(self.device, &desc) }
    }

    pub fn create_texture_view(&mut self, texture: TextureId, d: &TextureViewDesc) -> TextureViewId {
        let tex = self.tables.textures.ptr(texture.0);
        if tex.is_null() {
            self.bad_handle("create_texture_view: unknown texture");
            return TextureViewId(self.tables.views.insert(null_mut()));
        }
        // SAFETY: `tex` is a live texture from the adapter's handle table for this mutable adapter call.
        let requested_format = d.format.map(texture_format);
        let (parent_format, parent_usage) = unsafe { (wgpuTextureGetFormat(tex), wgpuTextureGetUsage(tex)) };
        let mut desc: WGPUTextureViewDescriptor = zeroed();
        desc.format = requested_format.unwrap_or(WGPUTextureFormat_Undefined);
        desc.dimension = d.dimension.map_or(WGPUTextureViewDimension_Undefined, view_dimension);
        desc.baseMipLevel = d.base_mip_level;
        desc.mipLevelCount = d.mip_level_count.unwrap_or(WGPU_MIP_LEVEL_COUNT_UNDEFINED);
        desc.baseArrayLayer = d.base_array_layer;
        desc.arrayLayerCount = d.array_layer_count.unwrap_or(WGPU_ARRAY_LAYER_COUNT_UNDEFINED);
        desc.aspect = texture_aspect(d.aspect);
        desc.usage = if requested_format.is_some_and(|format| format != parent_format) && parent_usage & WGPUTextureUsage_StorageBinding != 0 {
            parent_usage & !WGPUTextureUsage_StorageBinding
        } else {
            WGPUTextureUsage_None
        };
        // SAFETY: `tex` is a live texture (looked up in the table under the lock).
        let p = unsafe { wgpuTextureCreateView(tex, &desc) };
        TextureViewId(self.tables.views.insert(p))
    }

    pub fn create_sampler(&mut self, d: &SamplerDesc) -> SamplerId {
        let mut desc: WGPUSamplerDescriptor = zeroed();
        desc.addressModeU = address_mode(d.address_mode_u);
        desc.addressModeV = address_mode(d.address_mode_v);
        desc.addressModeW = address_mode(d.address_mode_w);
        desc.magFilter = filter_mode(d.mag_filter);
        desc.minFilter = filter_mode(d.min_filter);
        desc.mipmapFilter = mipmap_filter_mode(d.mipmap_filter);
        desc.lodMinClamp = d.lod_min_clamp;
        desc.lodMaxClamp = d.lod_max_clamp;
        desc.compare = d.compare.map_or(WGPUCompareFunction_Undefined, compare_function);
        desc.maxAnisotropy = d.max_anisotropy;
        // SAFETY: the device is live; `desc` outlives the call.
        let p = unsafe { wgpuDeviceCreateSampler(self.device, &desc) };
        SamplerId(self.tables.samplers.insert(p))
    }

    pub fn create_shader_module(&mut self, d: &ShaderModuleDesc) -> ShaderModuleId {
        let mut wgsl: WGPUShaderSourceWGSL = zeroed();
        wgsl.chain.sType = WGPUSType_ShaderSourceWGSL;
        wgsl.code = WGPUStringView { data: d.wgsl.as_ptr() as *const _, length: d.wgsl.len() };
        let mut desc: WGPUShaderModuleDescriptor = zeroed();
        desc.label = sv(&d.label);
        desc.nextInChain = &mut wgsl.chain;
        // SAFETY: the device is live; `desc`, the chained struct and the source string outlive the call.
        let p = unsafe { wgpuDeviceCreateShaderModule(self.device, &desc) };
        let id = self.tables.shaders.insert(p);
        #[cfg(not(feature = "browser"))]
        crate::pending::note_shader(id, &d.label, d.wgsl.len());
        ShaderModuleId(id)
    }

    pub fn create_bind_group_layout(&mut self, d: &BindGroupLayoutDesc) -> BindGroupLayoutId {
        let entries: Vec<WGPUBindGroupLayoutEntry> = d
            .entries
            .iter()
            .map(|e| {
                let mut r: WGPUBindGroupLayoutEntry = zeroed();
                r.binding = e.binding;
                r.visibility = e.visibility as WGPUShaderStage;
                match e.ty {
                    BindingType::Buffer { ty, has_dynamic_offset, min_binding_size } => {
                        r.buffer.type_ = buffer_binding_type(ty);
                        r.buffer.hasDynamicOffset = bool32(has_dynamic_offset);
                        r.buffer.minBindingSize = min_binding_size;
                    }
                    BindingType::Sampler(t) => r.sampler.type_ = sampler_binding_type(t),
                    BindingType::Texture { sample_type: st, view_dimension: vd, multisampled } => {
                        r.texture.sampleType = sample_type(st);
                        r.texture.viewDimension = view_dimension(vd);
                        r.texture.multisampled = bool32(multisampled);
                    }
                    BindingType::StorageTexture { access, format, view_dimension: vd } => {
                        r.storageTexture.access = storage_texture_access(access);
                        r.storageTexture.format = texture_format(format);
                        r.storageTexture.viewDimension = view_dimension(vd);
                    }
                }
                r
            })
            .collect();
        let mut desc: WGPUBindGroupLayoutDescriptor = zeroed();
        desc.entryCount = entries.len();
        desc.entries = if entries.is_empty() { null() } else { entries.as_ptr() };
        // SAFETY: the device is live; `desc` and `entries` outlive the call.
        let p = unsafe { wgpuDeviceCreateBindGroupLayout(self.device, &desc) };
        BindGroupLayoutId(self.tables.bgls.insert(p))
    }

    pub fn create_query_set(&mut self, d: &QuerySetDesc) -> QuerySetId {
        let mut desc: WGPUQuerySetDescriptor = zeroed();
        desc.label = sv(d.label);
        desc.type_ = query_type(d.kind);
        desc.count = d.count;
        // SAFETY: the device is live (main lock held); `desc` outlives the call.
        let p = unsafe { wgpuDeviceCreateQuerySet(self.device, &desc) };
        QuerySetId(self.tables.query_sets.insert(p))
    }

    pub fn create_pipeline_layout(&mut self, d: &PipelineLayoutDesc) -> PipelineLayoutId {
        let layouts: Vec<WGPUBindGroupLayout> = d.bind_group_layouts.iter().map(|l| self.tables.bgls.ptr(l.0)).collect();
        if layouts.iter().any(|p| p.is_null()) {
            self.bad_handle("create_pipeline_layout: unknown bind group layout");
            return PipelineLayoutId(self.tables.pipeline_layouts.insert(null_mut()));
        }
        let mut desc: WGPUPipelineLayoutDescriptor = zeroed();
        desc.bindGroupLayoutCount = layouts.len();
        desc.bindGroupLayouts = if layouts.is_empty() { null() } else { layouts.as_ptr() };
        // SAFETY: the device is live; `desc` and `layouts` outlive the call; the layouts are live table entries.
        let p = unsafe { wgpuDeviceCreatePipelineLayout(self.device, &desc) };
        PipelineLayoutId(self.tables.pipeline_layouts.insert(p))
    }

    pub fn create_render_pipeline(&mut self, d: &RenderPipelineDesc) -> RenderPipelineId {
        let layout = self.tables.pipeline_layouts.ptr(d.layout.0);
        let vs = self.tables.shaders.ptr(d.vertex.module.0);
        let fs = d.fragment.as_ref().map(|f| self.tables.shaders.ptr(f.module.0));
        if layout.is_null() || vs.is_null() || fs.is_some_and(|p| p.is_null()) {
            self.bad_handle("create_render_pipeline: unknown layout or shader module");
            return RenderPipelineId(self.tables.render_pipelines.insert(Pipe::Ready(null_mut())));
        }
        // Vertex buffers (attributes stay alive in `attrs`).
        let attrs: Vec<Vec<WGPUVertexAttribute>> = d
            .vertex_buffers
            .iter()
            .map(|b| {
                b.attributes
                    .iter()
                    .map(|a| {
                        let mut r: WGPUVertexAttribute = zeroed();
                        r.format = vertex_format(a.format);
                        r.offset = a.offset;
                        r.shaderLocation = a.shader_location;
                        r
                    })
                    .collect()
            })
            .collect();
        let buffers: Vec<WGPUVertexBufferLayout> = d
            .vertex_buffers
            .iter()
            .zip(&attrs)
            .map(|(b, a)| {
                let mut r: WGPUVertexBufferLayout = zeroed();
                r.stepMode = if b.step_instance { WGPUVertexStepMode_Instance } else { WGPUVertexStepMode_Vertex };
                r.arrayStride = b.array_stride;
                r.attributeCount = a.len();
                r.attributes = if a.is_empty() { null() } else { a.as_ptr() };
                r
            })
            .collect();
        let mut desc: WGPURenderPipelineDescriptor = zeroed();
        desc.label = sv(&d.label);
        desc.layout = layout;
        desc.vertex.module = vs;
        desc.vertex.entryPoint = sv(&d.vertex.entry_point);
        desc.vertex.bufferCount = buffers.len();
        desc.vertex.buffers = if buffers.is_empty() { null() } else { buffers.as_ptr() };
        let p = &d.primitive;
        desc.primitive.topology = primitive_topology(p.topology);
        desc.primitive.stripIndexFormat = p.strip_index_format.map_or(WGPUIndexFormat_Undefined, index_format);
        desc.primitive.frontFace = if p.front_ccw { WGPUFrontFace_CCW } else { WGPUFrontFace_CW };
        desc.primitive.cullMode = cull_mode(p.cull_mode);
        desc.primitive.unclippedDepth = bool32(p.unclipped_depth);
        desc.multisample.count = d.multisample.count;
        desc.multisample.mask = d.multisample.mask;
        desc.multisample.alphaToCoverageEnabled = bool32(d.multisample.alpha_to_coverage_enabled);

        let ds_state: Option<WGPUDepthStencilState> = d.depth_stencil.as_ref().map(|s| {
            let face = |f: &StencilFaceState| WGPUStencilFaceState {
                compare: compare_function(f.compare),
                failOp: stencil_operation(f.fail_op),
                depthFailOp: stencil_operation(f.depth_fail_op),
                passOp: stencil_operation(f.pass_op),
            };
            let mut r: WGPUDepthStencilState = zeroed();
            r.format = texture_format(s.format);
            r.depthWriteEnabled = optional_bool(s.depth_write_enabled);
            r.depthCompare = compare_function(s.depth_compare);
            r.stencilFront = face(&s.stencil_front);
            r.stencilBack = face(&s.stencil_back);
            r.stencilReadMask = s.stencil_read_mask;
            r.stencilWriteMask = s.stencil_write_mask;
            r.depthBias = s.depth_bias;
            r.depthBiasSlopeScale = s.depth_bias_slope_scale;
            r.depthBiasClamp = s.depth_bias_clamp;
            r
        });
        desc.depthStencil = ds_state.as_ref().map_or(null(), |s| s as *const _);

        // Fragment state: blend states are boxed so the targets can point at them.
        let blends: Vec<Option<Box<WGPUBlendState>>> = d
            .targets
            .iter()
            .map(|t| {
                t.and_then(|t| t.blend).map(|b| {
                    let comp = |c: &BlendComponent| WGPUBlendComponent {
                        operation: blend_operation(c.operation),
                        srcFactor: blend_factor(c.src_factor),
                        dstFactor: blend_factor(c.dst_factor),
                    };
                    Box::new(WGPUBlendState { color: comp(&b.color), alpha: comp(&b.alpha) })
                })
            })
            .collect();
        let targets: Vec<WGPUColorTargetState> = d
            .targets
            .iter()
            .zip(&blends)
            .map(|(t, b)| {
                let mut r: WGPUColorTargetState = zeroed();
                match t {
                    Some(t) => {
                        r.format = texture_format(t.format);
                        r.blend = b.as_ref().map_or(null(), |b| &**b as *const _);
                        r.writeMask = t.write_mask as WGPUColorWriteMask;
                    }
                    None => r.format = WGPUTextureFormat_Undefined, // a hole in the attachment list
                }
                r
            })
            .collect();
        let mut frag: WGPUFragmentState = zeroed();
        if let (Some(f), Some(module)) = (&d.fragment, fs) {
            frag.module = module;
            frag.entryPoint = sv(&f.entry_point);
            frag.targetCount = targets.len();
            frag.targets = if targets.is_empty() { null() } else { targets.as_ptr() };
            desc.fragment = &frag;
        }
        // SAFETY: the device is live; `desc` and everything it points to (locals above) outlive the call; every
        // handle was looked up in the tables under the lock and checked non-null.
        #[cfg(not(feature = "browser"))]
        if crate::pending::enabled() {
            // (Dawn's worker threads compile it; the first command list that uses it waits.)
            let what = crate::pending::describe(&[("vs", Some(d.vertex.module.0)), ("fs", d.fragment.as_ref().map(|f| f.module.0))]);
            let named = what.clone();
            let pending = unsafe { crate::pending::create_render(self, &desc, what) };
            let id = RenderPipelineId(self.tables.render_pipelines.insert(Pipe::Pending(pending)));
            if !named.is_empty() {
                eprintln!("Twilight: render pipeline {} is{named}", id.0);
            }
            return id;
        }
        let pipeline = unsafe { wgpuDeviceCreateRenderPipeline(self.device, &desc) };
        RenderPipelineId(self.tables.render_pipelines.insert(Pipe::Ready(pipeline)))
    }

    pub fn create_compute_pipeline(&mut self, d: &ComputePipelineDesc) -> ComputePipelineId {
        let layout = self.tables.pipeline_layouts.ptr(d.layout.0);
        let module = self.tables.shaders.ptr(d.compute.module.0);
        if layout.is_null() || module.is_null() {
            self.bad_handle("create_compute_pipeline: unknown layout or shader module");
            return ComputePipelineId(self.tables.compute_pipelines.insert(Pipe::Ready(null_mut())));
        }
        let mut desc: WGPUComputePipelineDescriptor = zeroed();
        desc.label = sv(&d.label);
        desc.layout = layout;
        desc.compute.module = module;
        desc.compute.entryPoint = sv(&d.compute.entry_point);
        // SAFETY: the device is live; `desc` outlives the call; the handles are live table entries.
        #[cfg(not(feature = "browser"))]
        if crate::pending::enabled() {
            let what = crate::pending::describe(&[("cs", Some(d.compute.module.0))]);
            let pending = unsafe { crate::pending::create_compute(self, &desc, what) };
            return ComputePipelineId(self.tables.compute_pipelines.insert(Pipe::Pending(pending)));
        }
        let p = unsafe { wgpuDeviceCreateComputePipeline(self.device, &desc) };
        ComputePipelineId(self.tables.compute_pipelines.insert(Pipe::Ready(p)))
    }

    pub fn create_bind_group(&mut self, d: &BindGroupDesc) -> BindGroupId {
        let layout = self.tables.bgls.ptr(d.layout.0);
        let mut missing = layout.is_null();
        let entries: Vec<WGPUBindGroupEntry> = d
            .entries
            .iter()
            .map(|e| {
                let mut r: WGPUBindGroupEntry = zeroed();
                r.binding = e.binding;
                match e.resource {
                    BindingResource::Buffer { buffer, offset, size } => {
                        r.buffer = self.tables.buffers.ptr(buffer.0);
                        r.offset = offset;
                        r.size = whole_size(size);
                        missing |= r.buffer.is_null();
                    }
                    BindingResource::Sampler(s) => {
                        r.sampler = self.tables.samplers.ptr(s.0);
                        missing |= r.sampler.is_null();
                    }
                    BindingResource::TextureView(v) => {
                        r.textureView = self.tables.views.ptr(v.0);
                        missing |= r.textureView.is_null();
                    }
                }
                r
            })
            .collect();
        if missing {
            self.bad_handle("create_bind_group: unknown layout or resource");
            return BindGroupId(self.tables.bind_groups.insert(null_mut()));
        }
        let mut desc: WGPUBindGroupDescriptor = zeroed();
        desc.layout = layout;
        desc.entryCount = entries.len();
        desc.entries = if entries.is_empty() { null() } else { entries.as_ptr() };
        // SAFETY: the device is live; `desc` and `entries` outlive the call; the handles are live table entries.
        let p = unsafe { wgpuDeviceCreateBindGroup(self.device, &desc) };
        BindGroupId(self.tables.bind_groups.insert(p))
    }
}
