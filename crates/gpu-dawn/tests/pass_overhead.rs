//! What a WebGPU render pass costs on the device: the same 90 draws to each of 4 layers of an array texture (a multisampled
//! Vulkan image is a texture of a layer for each sample), made as one pass for each draw and layer, or as one pass for each
//! layer. Needs a Dawn adapter; run with `--ignored --nocapture`.

use std::time::Instant;

use gpu::*;
use gpu_dawn::{DawnAdapter, DawnOptions};

const W: u32 = 1280;
const H: u32 = 720;
const LAYERS: u32 = 4;
const DRAWS: u32 = 90;

const SHADER: &str = "
struct V { @builtin(position) p: vec4f }
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) d: u32) -> V {
  let c = array(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0));
  let o = vec2f(f32(d % 9u) * 0.2 - 0.9, f32(d / 9u) * 0.18 - 0.9);
  var v: V;
  v.p = vec4f(o + c[i] * 0.35, 1.0 - f32(d) / 100.0, 1.0);
  return v;
}
@fragment fn fs() -> @location(0) vec4f { return vec4f(0.2, 0.4, 0.6, 1.0); }
";

fn pass(color: TextureViewId, depth: TextureViewId, clear: bool) -> Command {
    let (c, d) = if clear { (LoadOp::Clear([0.0; 4]), LoadOp::Clear(1.0)) } else { (LoadOp::Load, LoadOp::Load) };
    Command::BeginRenderPass(RenderPassDesc {
        color: vec![Some(ColorAttachment { view: color, resolve_target: None, depth_slice: None, load: c, store: true })],
        depth_stencil: Some(DepthStencilAttachment { view: depth, depth: Some((d, true)), stencil: None, depth_read_only: false, stencil_read_only: false }),
        occlusion_query_set: None,
    })
}

fn draw(d: u32) -> Command {
    Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: d }
}

#[test]
#[ignore]
fn passes_cost_what() {
    let Ok(a) = DawnAdapter::new(&DawnOptions::default()) else { return eprintln!("skipped: no Dawn adapter") };
    let texture = |label, format, usage| a.create_texture(&TextureDesc {
        label,
        size: Extent3d { width: W, height: H, depth_or_array_layers: LAYERS },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage,
        view_formats: vec![],
    });
    let color = texture("color", TextureFormat::Rgba8Unorm, texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC);
    let depth = texture("depth", TextureFormat::Depth32Float, texture_usage::RENDER_ATTACHMENT);
    let view = |t, format, layer| a.create_texture_view(t, &TextureViewDesc { format: Some(format), dimension: Some(ViewDimension::D2), base_array_layer: layer, array_layer_count: Some(1), ..Default::default() });
    let color_views: Vec<_> = (0..LAYERS).map(|l| view(color, TextureFormat::Rgba8Unorm, l)).collect();
    let depth_views: Vec<_> = (0..LAYERS).map(|l| view(depth, TextureFormat::Depth32Float, l)).collect();
    let module = a.create_shader_module(&ShaderModuleDesc { label: "tri".into(), wgsl: SHADER.into() });
    let layout = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![] });
    let pipeline = a.create_render_pipeline(&RenderPipelineDesc {
        label: "tri".into(),
        layout,
        vertex: ProgrammableStage { module, entry_point: "vs".into() },
        vertex_buffers: vec![],
        fragment: Some(ProgrammableStage { module, entry_point: "fs".into() }),
        targets: vec![Some(ColorTargetState { format: TextureFormat::Rgba8Unorm, blend: None, write_mask: 0xF })],
        primitive: PrimitiveState::default(),
        depth_stencil: Some(DepthStencilState {
            format: TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: CompareFunction::Less,
            stencil_front: StencilFaceState::default(),
            stencil_back: StencilFaceState::default(),
            stencil_read_mask: 0,
            stencil_write_mask: 0,
            depth_bias: 0,
            depth_bias_slope_scale: 0.0,
            depth_bias_clamp: 0.0,
        }),
        multisample: MultisampleState::default(),
    });
    let clear: Vec<Command> = (0..LAYERS as usize).flat_map(|l| [pass(color_views[l], depth_views[l], true), Command::EndRenderPass]).collect();
    let by_draw = |frames: u32| -> Vec<Command> {
        let mut c = Vec::new();
        for _ in 0..frames {
            c.extend(clear.iter().cloned());
            for d in 0..DRAWS {
                for l in 0..LAYERS as usize {
                    c.extend([pass(color_views[l], depth_views[l], false), Command::SetRenderPipeline(pipeline), draw(d), Command::EndRenderPass]);
                }
            }
        }
        c
    };
    let by_layer = |frames: u32| -> Vec<Command> {
        let mut c = Vec::new();
        for _ in 0..frames {
            c.extend(clear.iter().cloned());
            for l in 0..LAYERS as usize {
                c.extend([pass(color_views[l], depth_views[l], false), Command::SetRenderPipeline(pipeline)]);
                c.extend((0..DRAWS).map(draw));
                c.push(Command::EndRenderPass);
            }
        }
        c
    };
    let run = |name: &str, make: &dyn Fn(u32) -> Vec<Command>, passes: u32| {
        const FRAMES: u32 = 20;
        for _ in 0..2 {
            a.submit(CommandList { writes: vec![], commands: make(2) });
            let f = a.on_submitted_work_done();
            assert_eq!(a.wait(f, u64::MAX), WaitResult::Completed);
        }
        let start = Instant::now();
        const ROUNDS: u32 = 10;
        for _ in 0..ROUNDS {
            a.submit(CommandList { writes: vec![], commands: make(FRAMES) });
            let f = a.on_submitted_work_done();
            assert_eq!(a.wait(f, u64::MAX), WaitResult::Completed);
        }
        let per_frame = start.elapsed().as_secs_f64() * 1e3 / f64::from(ROUNDS * FRAMES);
        eprintln!("{name}: {per_frame:.3} ms per frame of {passes} passes and {} draws ({:.1} us per pass)", DRAWS * LAYERS, per_frame * 1e3 / f64::from(passes));
    };
    run("a pass for each draw and layer", &by_draw, DRAWS * LAYERS + LAYERS);
    run("a pass for each layer        ", &by_layer, LAYERS * 2);
    assert!(a.take_errors().is_empty());
}
