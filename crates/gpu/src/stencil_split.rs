//! `depth32float-stencil8` on a device without the feature: a texture of the format is a `depth32float` texture and a `stencil8` texture of the
//! same size. The engine above sees the format as it is. Every operation on an aspect goes to the texture that holds it; a render pass goes to
//! the one its pipelines use, as both cannot be attached at once. A pass whose pipelines use both applies them independently, so it is for passes
//! without a dependence between the tests (clears and blits); the engine draws with the depth and stencil tests of one draw in dependent passes
//! ([`GraphicsAdapter::stencil_is_split`]).

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use crate::adapter::*;
use crate::command::*;
use crate::desc::*;
use crate::features::*;
use crate::format::*;
use crate::handles::*;
use crate::limits::*;
use crate::pipeline::*;

const VIRTUAL: TextureFormat = TextureFormat::Depth32FloatStencil8;

#[derive(Default)]
struct Tables {
    /// A texture of the format: the texture of its stencil.
    textures: HashMap<TextureId, TextureId>,
    /// A texture of the format held in pieces (`TexturePiece`): its depth pieces, each also in `textures` with its stencil piece.
    pieces: HashMap<TextureId, Vec<TextureId>>,
    /// A view of the depth of such a texture: the texture and what the view shows.
    views: HashMap<TextureViewId, (TextureId, TextureViewDesc)>,
    /// The view of the stencil beside a view of the depth.
    stencil_views: HashMap<TextureViewId, TextureViewId>,
    /// A pipeline with the format, and its pipelines for a pass on the stencil (with color, without).
    pipelines: HashMap<RenderPipelineId, Pipeline>,
}

struct Pipeline {
    desc: RenderPipelineDesc,
    uses_depth: bool,
    uses_stencil: bool,
    on_stencil: [Option<RenderPipelineId>; 2],
}

/// The adapter of a device without the feature.
pub struct StencilSplit {
    inner: SharedAdapter,
    features: Features,
    tables: Mutex<Tables>,
}

/// `inner`, or where it lacks the feature the adapter that gives it for the OpenGL engine.
pub fn with_split_stencil(inner: SharedAdapter) -> SharedAdapter {
    if inner.features().has(Feature::Depth32FloatStencil8) {
        return inner;
    }
    let mut features = inner.features();
    features.insert(Feature::Depth32FloatStencil8);
    Arc::new(StencilSplit { inner, features, tables: Mutex::new(Tables::default()) })
}

fn face_is_used(f: &StencilFaceState) -> bool {
    f.compare != CompareFunction::Always || f.fail_op != StencilOperation::Keep || f.depth_fail_op != StencilOperation::Keep || f.pass_op != StencilOperation::Keep
}

impl StencilSplit {
    fn tables(&self) -> std::sync::MutexGuard<'_, Tables> {
        self.tables.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn stencil_view(&self, t: &mut Tables, view: TextureViewId) -> Option<TextureViewId> {
        if let Some(&s) = t.stencil_views.get(&view) {
            return Some(s);
        }
        let (texture, desc) = t.views.get(&view)?.clone();
        let stencil = *t.textures.get(&texture)?;
        let s = self.inner.create_texture_view(stencil, &TextureViewDesc { format: None, aspect: TextureAspect::All, ..desc });
        t.stencil_views.insert(view, s);
        Some(s)
    }

    fn pipeline_on_stencil(&self, t: &mut Tables, id: RenderPipelineId, color: bool) -> RenderPipelineId {
        let Some(p) = t.pipelines.get_mut(&id) else { return id };
        let k = usize::from(color);
        if let Some(v) = p.on_stencil[k] {
            return v;
        }
        let mut desc = p.desc.clone();
        if let Some(ds) = desc.depth_stencil.as_mut() {
            ds.format = TextureFormat::Stencil8;
            ds.depth_write_enabled = false;
            ds.depth_compare = CompareFunction::Always;
            ds.depth_bias = 0;
            ds.depth_bias_slope_scale = 0.0;
            ds.depth_bias_clamp = 0.0;
        }
        if !color {
            for c in desc.targets.iter_mut().flatten() {
                c.write_mask = 0;
                c.blend = None;
            }
            // (Its depth is the other pass's: a shader that writes it does not fit an attachment without depth.)
            if p.desc.depth_stencil.is_some_and(|d| d.depth_write_enabled) {
                let module = self.inner.create_shader_module(&ShaderModuleDesc { label: "stencil of a depth write".into(), wgsl: "@fragment fn main() {}\n".into() });
                desc.fragment = Some(ProgrammableStage { module, entry_point: "main".into() });
            }
        }
        let v = self.inner.create_render_pipeline(&desc);
        p.on_stencil[k] = Some(v);
        v
    }

    fn map_copy(t: &Tables, c: TextureCopy) -> TextureCopy {
        match (t.textures.get(&c.texture), c.aspect) {
            (Some(&s), TextureAspect::StencilOnly) => TextureCopy { texture: s, aspect: TextureAspect::All, ..c },
            (Some(_), _) => TextureCopy { aspect: TextureAspect::All, ..c },
            _ => c,
        }
    }

    /// The commands of a list for the two textures.
    fn rewrite(&self, commands: Vec<Command>) -> Vec<Command> {
        let mut t = self.tables();
        if t.textures.is_empty() {
            return commands;
        }
        let mut out = Vec::with_capacity(commands.len());
        let mut it = commands.into_iter();
        while let Some(c) = it.next() {
            match c {
                Command::BeginRenderPass(desc) if desc.depth_stencil.is_some_and(|d| t.views.contains_key(&d.view)) => {
                    let mut body = Vec::new();
                    for b in it.by_ref() {
                        let end = b == Command::EndRenderPass;
                        body.push(b);
                        if end {
                            break;
                        }
                    }
                    self.rewrite_pass(&mut t, desc, body, &mut out);
                }
                Command::CopyBufferToTexture { src, dst, size } => out.push(Command::CopyBufferToTexture { src, dst: Self::map_copy(&t, dst), size }),
                Command::CopyTextureToBuffer { src, dst, size } => out.push(Command::CopyTextureToBuffer { src: Self::map_copy(&t, src), dst, size }),
                Command::CopyTextureToTexture { src, dst, size } => {
                    if let (Some(&ss), Some(&ds)) = (t.textures.get(&src.texture), t.textures.get(&dst.texture)) {
                        out.push(Command::CopyTextureToTexture { src: TextureCopy { texture: ss, ..src }, dst: TextureCopy { texture: ds, ..dst }, size });
                    }
                    out.push(Command::CopyTextureToTexture { src, dst, size });
                }
                other => out.push(other),
            }
        }
        out
    }

    fn rewrite_pass(&self, t: &mut Tables, desc: RenderPassDesc, body: Vec<Command>, out: &mut Vec<Command>) {
        let Some(ds) = desc.depth_stencil else { return };
        let (mut uses_depth, mut uses_stencil) = (false, false);
        for b in &body {
            if let Command::SetRenderPipeline(p) = b {
                if let Some(p) = t.pipelines.get(p) {
                    uses_depth |= p.uses_depth;
                    uses_stencil |= p.uses_stencil;
                }
            }
        }
        let on_depth = uses_depth || !uses_stencil;
        let stencil_view = self.stencil_view(t, ds.view);
        let depth_att = |depth: Option<(LoadOp<f32>, bool)>| DepthStencilAttachment {
            view: ds.view,
            depth: if ds.depth_read_only { None } else { Some(depth.unwrap_or((LoadOp::Load, true))) },
            stencil: None,
            depth_read_only: ds.depth_read_only,
            stencil_read_only: false,
        };
        let stencil_att = |view: TextureViewId, stencil: Option<(LoadOp<u32>, bool)>| DepthStencilAttachment {
            view,
            depth: None,
            stencil: if ds.stencil_read_only { None } else { Some(stencil.unwrap_or((LoadOp::Load, true))) },
            depth_read_only: false,
            stencil_read_only: ds.stencil_read_only,
        };
        // A clear of the aspect whose pass is not the one that clears it.
        let bare = |att| Command::BeginRenderPass(RenderPassDesc { color: Vec::new(), depth_stencil: Some(att), occlusion_query_set: None });
        if !uses_stencil {
            if let (Some(sv), Some((op @ LoadOp::Clear(_), store))) = (stencil_view, ds.stencil) {
                out.push(bare(stencil_att(sv, Some((op, store)))));
                out.push(Command::EndRenderPass);
            }
        }
        if !on_depth {
            if let Some((op @ LoadOp::Clear(_), store)) = ds.depth {
                out.push(bare(depth_att(Some((op, store)))));
                out.push(Command::EndRenderPass);
            }
        }
        if on_depth {
            out.push(Command::BeginRenderPass(RenderPassDesc { depth_stencil: Some(depth_att(ds.depth)), ..desc.clone() }));
            out.extend(body.iter().cloned());
        }
        if uses_stencil {
            let Some(sv) = stencil_view else { return };
            // (After a pass that had the color: what it wrote stays.)
            let color: Vec<Option<ColorAttachment>> = if on_depth {
                desc.color.iter().map(|c| c.map(|c| ColorAttachment { load: LoadOp::Load, store: true, resolve_target: None, ..c })).collect()
            } else {
                desc.color.clone()
            };
            out.push(Command::BeginRenderPass(RenderPassDesc { color, depth_stencil: Some(stencil_att(sv, ds.stencil)), occlusion_query_set: if on_depth { None } else { desc.occlusion_query_set } }));
            for b in body {
                match b {
                    Command::SetRenderPipeline(p) => out.push(Command::SetRenderPipeline(self.pipeline_on_stencil(t, p, !on_depth))),
                    Command::BeginOcclusionQuery(_) | Command::EndOcclusionQuery if on_depth => {}
                    other => out.push(other),
                }
            }
        }
    }
}

impl GraphicsAdapter for StencilSplit {
    fn limits(&self) -> &Limits {
        self.inner.limits()
    }
    fn features(&self) -> Features {
        self.features
    }
    fn info(&self) -> &AdapterInfo {
        self.inner.info()
    }
    fn device_limits(&self) -> &Limits {
        self.inner.device_limits()
    }
    fn texture_pieces(&self, texture: TextureId) -> Option<Vec<crate::TexturePiece>> {
        let depth = self.inner.texture_pieces(texture)?;
        // (A texture of the format: each depth piece is a texture of the format too, with the stencil piece of the same place, so that the views
        // and passes of a piece are split as the whole texture's are.)
        let mut t = self.tables();
        if let Some(&stencil) = t.textures.get(&texture) {
            if !t.pieces.contains_key(&texture) {
                let stencils = self.inner.texture_pieces(stencil).unwrap_or_default();
                let mut ids = Vec::new();
                for d in &depth {
                    if let Some(s) = stencils.iter().find(|s| (s.layer0, s.level0, s.x0, s.y0) == (d.layer0, d.level0, d.x0, d.y0)) {
                        t.textures.insert(d.texture, s.texture);
                        ids.push(d.texture);
                    }
                }
                t.pieces.insert(texture, ids);
            }
        }
        Some(depth)
    }
    fn stencil_is_split(&self) -> bool {
        true
    }
    fn create_buffer(&self, desc: &BufferDesc) -> BufferId {
        self.inner.create_buffer(desc)
    }
    fn create_texture(&self, desc: &TextureDesc) -> TextureId {
        if desc.format != VIRTUAL {
            return self.inner.create_texture(desc);
        }
        let view_formats = Vec::new();
        let depth = self.inner.create_texture(&TextureDesc { format: TextureFormat::Depth32Float, view_formats: view_formats.clone(), ..desc.clone() });
        let stencil = self.inner.create_texture(&TextureDesc { format: TextureFormat::Stencil8, view_formats, ..desc.clone() });
        self.tables().textures.insert(depth, stencil);
        depth
    }
    fn create_texture_view(&self, texture: TextureId, desc: &TextureViewDesc) -> TextureViewId {
        let mut t = self.tables();
        let Some(&stencil) = t.textures.get(&texture) else {
            drop(t);
            return self.inner.create_texture_view(texture, desc);
        };
        if desc.aspect == TextureAspect::StencilOnly {
            return self.inner.create_texture_view(stencil, &TextureViewDesc { format: None, aspect: TextureAspect::All, ..desc.clone() });
        }
        let plain = TextureViewDesc { format: None, aspect: TextureAspect::All, ..desc.clone() };
        let v = self.inner.create_texture_view(texture, &plain);
        t.views.insert(v, (texture, plain));
        v
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> SamplerId {
        self.inner.create_sampler(desc)
    }
    fn create_shader_module(&self, desc: &ShaderModuleDesc) -> ShaderModuleId {
        self.inner.create_shader_module(desc)
    }
    fn create_bind_group_layout(&self, desc: &BindGroupLayoutDesc) -> BindGroupLayoutId {
        self.inner.create_bind_group_layout(desc)
    }
    fn create_pipeline_layout(&self, desc: &PipelineLayoutDesc) -> PipelineLayoutId {
        self.inner.create_pipeline_layout(desc)
    }
    fn create_render_pipeline(&self, desc: &RenderPipelineDesc) -> RenderPipelineId {
        let Some(ds) = desc.depth_stencil.filter(|d| d.format == VIRTUAL) else {
            return self.inner.create_render_pipeline(desc);
        };
        let uses_stencil = (face_is_used(&ds.stencil_front) || face_is_used(&ds.stencil_back)) && (ds.stencil_read_mask != 0 || ds.stencil_write_mask != 0);
        let uses_depth = ds.depth_write_enabled || ds.depth_compare != CompareFunction::Always;
        let mut plain = desc.clone();
        plain.depth_stencil = Some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            stencil_front: StencilFaceState::default(),
            stencil_back: StencilFaceState::default(),
            stencil_read_mask: 0,
            stencil_write_mask: 0,
            ..ds
        });
        let id = self.inner.create_render_pipeline(&plain);
        self.tables().pipelines.insert(id, Pipeline { desc: desc.clone(), uses_depth, uses_stencil, on_stencil: [None, None] });
        id
    }
    fn create_compute_pipeline(&self, desc: &ComputePipelineDesc) -> ComputePipelineId {
        self.inner.create_compute_pipeline(desc)
    }
    fn create_bind_group(&self, desc: &BindGroupDesc) -> BindGroupId {
        self.inner.create_bind_group(desc)
    }
    fn create_query_set(&self, desc: &QuerySetDesc) -> QuerySetId {
        self.inner.create_query_set(desc)
    }
    fn release(&self, resource: Resource) {
        let mut t = self.tables();
        match resource {
            Resource::Texture(id) => {
                // (The pieces of a texture held in pieces are released with it by the layer under this one.)
                for p in t.pieces.remove(&id).unwrap_or_default() {
                    t.textures.remove(&p);
                }
                if let Some(s) = t.textures.remove(&id) {
                    self.inner.release(Resource::Texture(s));
                }
            }
            Resource::TextureView(id) => {
                t.views.remove(&id);
                if let Some(s) = t.stencil_views.remove(&id) {
                    self.inner.release(Resource::TextureView(s));
                }
            }
            Resource::RenderPipeline(id) => {
                if let Some(p) = t.pipelines.remove(&id) {
                    for v in p.on_stencil.into_iter().flatten() {
                        self.inner.release(Resource::RenderPipeline(v));
                    }
                }
            }
            _ => {}
        }
        drop(t);
        self.inner.release(resource);
    }
    fn write_buffer(&self, buffer: BufferId, offset: u64, data: &[u8]) {
        self.inner.write_buffer(buffer, offset, data);
    }
    fn submit(&self, mut cmds: CommandList) -> SubmissionId {
        cmds.commands = self.rewrite(std::mem::take(&mut cmds.commands));
        self.inner.submit(cmds)
    }
    fn submit_from(&self, upload: Option<(BufferId, &[u8])>, cmds: &mut CommandList) -> SubmissionId {
        cmds.commands = self.rewrite(std::mem::take(&mut cmds.commands));
        self.inner.submit_from(upload, cmds)
    }
    fn arena_memory(&self, len: usize) -> Option<NonNull<u8>> {
        self.inner.arena_memory(len)
    }
    fn arena_memory_unused(&self, memory: NonNull<u8>) {
        self.inner.arena_memory_unused(memory);
    }
    fn readback(&self, src: &ReadSource) -> Readback {
        if let ReadSource::Texture { texture, mip_level, origin, size, aspect, bytes_per_texel } = *src {
            let t = self.tables();
            if let Some(&stencil) = t.textures.get(&texture) {
                let texture = if aspect == TextureAspect::StencilOnly { stencil } else { texture };
                drop(t);
                return self.inner.readback(&ReadSource::Texture { texture, mip_level, origin, size, aspect: TextureAspect::All, bytes_per_texel });
            }
        }
        self.inner.readback(src)
    }
    fn take_readback(&self, id: ReadbackId) -> Option<Vec<u8>> {
        self.inner.take_readback(id)
    }
    fn release_readback(&self, id: ReadbackId) {
        self.inner.release_readback(id);
    }
    fn on_submitted_work_done(&self) -> FutureId {
        self.inner.on_submitted_work_done()
    }
    fn poll(&self, future: FutureId) -> bool {
        self.inner.poll(future)
    }
    fn wait(&self, future: FutureId, timeout_ns: u64) -> WaitResult {
        self.inner.wait(future, timeout_ns)
    }
    fn release_future(&self, future: FutureId) {
        self.inner.release_future(future);
    }
    fn completed_at_ns(&self, future: FutureId) -> Option<u64> {
        self.inner.completed_at_ns(future)
    }
    fn device_lost(&self) -> Option<LostReason> {
        self.inner.device_lost()
    }
    fn take_errors(&self) -> Vec<String> {
        self.inner.take_errors()
    }
    fn take_errors_async(&self) -> Vec<String> {
        self.inner.take_errors_async()
    }
    fn out_of_memory_count(&self) -> u64 {
        self.inner.out_of_memory_count()
    }
    fn out_of_memory_count_async(&self) -> u64 {
        self.inner.out_of_memory_count_async()
    }
    fn create_surface(&self, desc: &SurfaceDesc) -> SurfaceId {
        self.inner.create_surface(desc)
    }
    fn present(&self, surface: SurfaceId, texture: TextureId) -> Presented {
        self.inner.present(surface, texture)
    }
    fn release_surface(&self, surface: SurfaceId) {
        self.inner.release_surface(surface);
    }
}
