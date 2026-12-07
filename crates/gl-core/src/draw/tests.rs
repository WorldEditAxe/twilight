//! Unit tests of the draw spine (fake adapter).

use gpu::Command;

use super::*;
use crate::buffers::BufRef;
use crate::context::test_context;
use crate::enums::*;

const VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nout vec4 v;\nvoid main() { v = pos; gl_Position = pos; }\n";
const FS: &str = "#version 450\nin vec4 v;\nlayout(location = 0) out vec4 c;\nvoid main() { c = v; }\n";

fn program(c: &mut Context, vs: &str, fs: &str) -> u32 {
    let mut sh = |ty, src: &str| {
        let s = c.create_shader(ty).unwrap();
        c.shader_source(s, 1, &[src.to_string()]).unwrap();
        c.compile_shader(s).unwrap();
        s
    };
    let v = sh(GL_VERTEX_SHADER, vs);
    let f = sh(GL_FRAGMENT_SHADER, fs);
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    c.link_program(p).unwrap();
    p
}

/// A context with a linked program in use and a vertex buffer of `n` vec4s feeding attribute 0.
fn setup() -> (Context, std::sync::Arc<gpu::testing::NullAdapter>) {
    prepared(test_context())
}

/// [`setup`] for a context made by `test_context_with` (its own configuration).
fn prepared(pair: (Context, std::sync::Arc<gpu::testing::NullAdapter>)) -> (Context, std::sync::Arc<gpu::testing::NullAdapter>) {
    let (mut c, a) = pair;
    let p = program(&mut c, VS, FS);
    c.use_program(p).unwrap();
    let b = c.create_buffers(1).unwrap()[0];
    c.buffer_data(BufRef::Named(b), 3 * 16, Some(&[0u8; 48]), GL_STATIC_DRAW).unwrap();
    c.draw.vao_stub = Some(VaoSnapshot {
        attribs: vec![VaoAttrib { enabled: true, size: 4, ty: GL_FLOAT, ..VaoAttrib::default() }],
        bindings: vec![VaoBinding { buffer: b, offset: 0, stride: 16, divisor: 0, client: None }],
        element_buffer: 0,
        is_default: false,
    });
    (c, a)
}

fn submitted(c: &mut Context, a: &gpu::testing::NullAdapter) -> Vec<Command> {
    c.submit();
    a.submitted().into_iter().flat_map(|l| l.commands).collect()
}

fn api_draw(c: &mut Context) {
    c.begin_gl_command(true);
    let result = c.draw_arrays(GL_TRIANGLES, 0, 3);
    c.record(result.clone());
    c.end_gl_command();
    result.unwrap();
}

#[test]
fn simple_draw_records_pipeline_bind_groups_and_a_draw() {
    let (mut c, a) = setup();
    c.draw_arrays(GL_TRIANGLES, 0, 3).unwrap();
    let cmds = submitted(&mut c, &a);
    assert!(cmds.iter().any(|x| matches!(x, Command::BeginRenderPass(_))), "{cmds:?}");
    assert!(cmds.iter().any(|x| matches!(x, Command::SetRenderPipeline(_))));
    assert_eq!(cmds.iter().filter(|x| matches!(x, Command::SetBindGroup { .. })).count(), 2);
    assert!(cmds.iter().any(|x| matches!(x, Command::SetVertexBuffer { slot: 0, .. })));
    assert!(cmds.iter().any(|x| matches!(x, Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 })));
    assert_eq!(c.get_error(), GL_NO_ERROR);
}

#[test]
fn draws_into_an_emulated_default_framebuffer_run_once_per_sample() {
    // 8 samples: WebGPU has no such multisample buffer, so the default framebuffer is one array layer per sample.
    let (mut c, a) = prepared(crate::context::test_context_with(|at| at.samples = 8));
    c.draw_arrays(GL_TRIANGLES, 0, 3).unwrap();
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.iter().filter(|x| matches!(x, Command::Draw { .. })).count(), 8, "{cmds:?}");
    // Each sample's pass renders to the layer of that sample.
    let created = a.created_views();
    let mut layers: Vec<u32> = cmds
        .iter()
        .filter_map(|x| match x {
            Command::BeginRenderPass(p) => p.color[0].map(|att| created.iter().find(|v| v.0 == att.view).unwrap().2.base_array_layer),
            _ => None,
        })
        .collect();
    layers.sort_unstable();
    layers.dedup();
    assert_eq!(layers, (0..8).collect::<Vec<u32>>());
}

#[test]
fn second_draw_skips_redundant_state() {
    let (mut c, a) = setup();
    api_draw(&mut c);
    api_draw(&mut c);
    assert!(c.draw.single_plan.is_some());
    api_draw(&mut c);
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.iter().filter(|x| matches!(x, Command::SetRenderPipeline(_))).count(), 1);
    assert_eq!(cmds.iter().filter(|x| matches!(x, Command::Draw { .. })).count(), 3);
}

#[test]
fn cached_array_draw_validates_ranges_and_records_changed_parameters() {
    let (mut c, a) = setup();
    api_draw(&mut c);
    api_draw(&mut c);
    // Vertex fetch validation uses GPU storage, which includes a 16-byte padding region beyond this 48-byte buffer.
    let buffer = c.draw.vao_stub.as_ref().unwrap().bindings[0].buffer;
    assert_eq!(c.buffer_gpu(buffer).unwrap().1, 64);
    c.begin_gl_command(true);
    c.draw_arrays(GL_TRIANGLES, 1, 2).unwrap();
    assert_eq!(c.draw_arrays(GL_TRIANGLES, 2, 3).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.draw_arrays(GL_TRIANGLES, -1, 2).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.draw_arrays(GL_TRIANGLES, 0, -1).unwrap_err().code, GL_INVALID_VALUE);
    c.end_gl_command();
    let cmds = submitted(&mut c, &a);
    let draws: Vec<_> = cmds.iter().filter_map(|x| match x {
        Command::Draw { vertex_count, first_vertex, .. } => Some((*first_vertex, *vertex_count)),
        _ => None,
    }).collect();
    assert_eq!(draws, [(0, 3), (0, 3), (1, 2)]);
}

#[test]
fn cached_array_draw_drops_out_of_bounds_fetch_in_robust_context() {
    let (mut c, a) = prepared(crate::context::test_context_with(|at| at.robust_access = true));
    api_draw(&mut c);
    api_draw(&mut c);
    c.begin_gl_command(true);
    c.draw_arrays(GL_TRIANGLES, 2, 3).unwrap();
    c.draw_arrays(GL_TRIANGLES, 1, 2).unwrap();
    c.end_gl_command();
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.iter().filter(|x| matches!(x, Command::Draw { .. })).count(), 3);
    assert_eq!(c.get_error(), GL_NO_ERROR);
}

#[test]
fn cached_draw_reestablishes_state_after_foreign_pass_command() {
    let (mut c, a) = setup();
    api_draw(&mut c);
    api_draw(&mut c);
    let expected = c.draw.pass.as_ref().unwrap().pipeline.unwrap();
    c.stream.pass_command(Command::SetRenderPipeline(gpu::RenderPipelineId(expected.0 + 1000)));
    api_draw(&mut c);
    let cmds = submitted(&mut c, &a);
    let pipelines: Vec<_> = cmds.iter().filter_map(|x| match x {
        Command::SetRenderPipeline(p) => Some(*p),
        _ => None,
    }).collect();
    assert_eq!(pipelines, [expected, gpu::RenderPipelineId(expected.0 + 1000), expected]);
    assert_eq!(cmds.iter().filter(|x| matches!(x, Command::SetBindGroup { .. })).count(), 4);
    assert_eq!(cmds.iter().filter(|x| matches!(x, Command::Draw { .. })).count(), 3);
}

#[test]
fn cached_draw_with_empty_scissor_keeps_dropping_draws() {
    let (mut c, a) = setup();
    c.enable(GL_SCISSOR_TEST).unwrap();
    c.scissor(0, 0, 0, 0).unwrap();
    for _ in 0..4 {
        api_draw(&mut c);
    }
    let cmds = submitted(&mut c, &a);
    assert!(!cmds.iter().any(|x| matches!(x, Command::Draw { .. })));
}

#[test]
fn sampler_uniform_change_rebuilds_cached_bind_groups() {
    use crate::programs::uniforms::UniformValues;
    use crate::textures::TexRef;
    let (mut c, a) = setup();
    let p = program(&mut c, VS, "#version 450\nuniform sampler2D tex; in vec4 v; layout(location=0) out vec4 color; void main() { color=texture(tex, v.xy); }");
    c.use_program(p).unwrap();
    let loc = c.get_uniform_location(p, "tex").unwrap();
    let textures = c.create_textures(GL_TEXTURE_2D, 2).unwrap();
    for (unit, &tex) in textures.iter().enumerate() {
        c.tex_storage(2, TexRef::Named(tex), 1, GL_RGBA8, 4, 4, 1).unwrap();
        c.bind_texture_unit(unit as u32, tex).unwrap();
    }
    api_draw(&mut c);
    api_draw(&mut c);
    assert!(c.draw.single_plan.is_some());
    c.begin_gl_command(true);
    let result = c.uniform(loc, 1, UniformValues::I32(&[1]), 1, "glUniform1i");
    c.record(result.clone());
    c.end_gl_command();
    result.unwrap();
    api_draw(&mut c);
    let cmds = submitted(&mut c, &a);
    let groups: Vec<_> = cmds.iter().filter_map(|cmd| match cmd {
        Command::SetBindGroup { index: 1, group, .. } => Some(group),
        _ => None,
    }).collect();
    assert_eq!(groups.len(), 2);
    assert_ne!(groups[0], groups[1]);
}

#[test]
fn uniform_update_refreshes_cached_draw_state() {
    let (mut c, a) = setup();
    c.draw.draw_records = false;
    let p = program(&mut c, "#version 450\nlayout(location = 0) uniform vec4 u; layout(location = 0) in vec4 pos; out vec4 v; void main() { v = pos + u; gl_Position = pos; }\n", FS);
    c.use_program(p).unwrap();
    let loc = c.get_uniform_location(p, "u").unwrap();
    api_draw(&mut c);
    api_draw(&mut c);
    assert!(c.draw.single_plan.is_some());
    c.begin_gl_command(true);
    c.uniform(loc, 1, crate::programs::uniforms::UniformValues::F32(&[1.0, 0.0, 0.0, 0.0]), 4, "test uniform").unwrap();
    c.record(Ok(()));
    c.end_gl_command();
    api_draw(&mut c);
    let cmds = submitted(&mut c, &a);
    assert_eq!(cmds.iter().filter(|x| matches!(x, Command::SetRenderPipeline(_))).count(), 1);
    assert_eq!(cmds.iter().filter(|x| matches!(x, Command::Draw { .. })).count(), 3);
    let offsets: Vec<_> = cmds.iter().filter_map(|x| match x {
        Command::SetBindGroup { index: 0, dynamic_offsets, .. } => Some(dynamic_offsets),
        _ => None,
    }).collect();
    assert_eq!(offsets.len(), 2);
    assert_ne!(offsets[0], offsets[1]);
}

#[test]
fn recorded_state_command_invalidates_single_draw_plan() {
    let (mut c, _) = setup();
    api_draw(&mut c);
    api_draw(&mut c);
    assert!(c.draw.single_plan.is_some());
    c.begin_gl_command(false);
    let r = c.enable(GL_BLEND);
    c.record(r);
    c.end_gl_command();
    assert!(c.draw.single_plan.is_none());
}

#[test]
fn direct_core_draw_rebuilds_after_buffer_storage_changes() {
    let (mut c, a) = setup();
    api_draw(&mut c);
    api_draw(&mut c);
    assert!(c.draw.single_plan.is_some());
    let buffer = c.draw.vao_stub.as_ref().unwrap().bindings[0].buffer;
    c.buffer_data(BufRef::Named(buffer), 48, Some(&[1; 48]), GL_STATIC_DRAW).unwrap();
    c.draw_arrays(GL_TRIANGLES, 0, 3).unwrap();
    assert!(c.draw.single_plan.is_none());
    let cmds = submitted(&mut c, &a);
    let buffers: Vec<_> = cmds.iter().filter_map(|cmd| match cmd {
        Command::SetVertexBuffer { buffer, .. } => Some(buffer),
        _ => None,
    }).collect();
    assert_eq!(buffers.len(), 2);
    assert_ne!(buffers[0], buffers[1]);
}

#[test]
fn shared_context_resource_changes_rebuild_vertex_inputs() {
    let (mut c, a) = setup();
    api_draw(&mut c);
    api_draw(&mut c);
    assert!(c.draw.single_plan.is_some());
    let mut other = Context::new(a.clone(), &crate::ContextAttribs::default(), Some(c.share_group().clone()));
    let buffer = c.draw.vao_stub.as_ref().unwrap().bindings[0].buffer;
    other.buffer_data(BufRef::Named(buffer), 48, Some(&[2; 48]), GL_STATIC_DRAW).unwrap();
    drop(other);
    api_draw(&mut c);
    assert!(c.draw.single_plan.is_none());
    let cmds = submitted(&mut c, &a);
    let buffers: Vec<_> = cmds.iter().filter_map(|cmd| match cmd {
        Command::SetVertexBuffer { buffer, .. } => Some(buffer),
        _ => None,
    }).collect();
    assert_eq!(buffers.len(), 2);
    assert_ne!(buffers[0], buffers[1]);
}

#[test]
fn indexed_u8_indices_become_u16() {
    let (mut c, a) = setup();
    let eb = c.create_buffers(1).unwrap()[0];
    c.buffer_data(BufRef::Named(eb), 3, Some(&[0, 1, 2]), GL_STATIC_DRAW).unwrap();
    c.draw.vao_stub.as_mut().unwrap().element_buffer = eb;
    c.draw_elements(GL_TRIANGLES, 3, GL_UNSIGNED_BYTE, Indices::Offset(0)).unwrap();
    let cmds = submitted(&mut c, &a);
    assert!(cmds.iter().any(|x| matches!(x, Command::SetIndexBuffer { format: gpu::IndexFormat::Uint16, .. })), "{cmds:?}");
    assert!(cmds.iter().any(|x| matches!(x, Command::DrawIndexed { index_count: 3, .. })));
}

#[test]
fn triangle_fan_is_expanded_to_a_list() {
    let (mut c, a) = setup();
    c.draw_arrays(GL_TRIANGLE_FAN, 0, 4).unwrap();
    let cmds = submitted(&mut c, &a);
    assert!(cmds.iter().any(|x| matches!(x, Command::DrawIndexed { index_count: 6, .. })), "{cmds:?}");
}

#[test]
fn errors_follow_the_validation_order() {
    let (mut c, _) = setup();
    assert_eq!(c.draw_arrays(0x1234, 0, 3).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.draw_arrays(GL_TRIANGLES, 0, -1).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.draw_arrays(GL_TRIANGLES, -1, 3).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.draw_elements(GL_TRIANGLES, 3, 0x1234, Indices::None).unwrap_err().code, GL_INVALID_ENUM);
    // A buffer too small for the draw.
    assert_eq!(c.draw_arrays(GL_TRIANGLES, 0, 30).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn polygon_offset_plan_for_depth24_is_constant_part() {
    let (mut c, _) = setup();
    c.enable(GL_POLYGON_OFFSET_FILL).unwrap();
    c.polygon_offset(0.0, 2.0, 0.0);
    c.draw.offset_draw_mode = GL_TRIANGLES;
    let t = c.draw_render_targets().unwrap();
    // (WebGPU's depth bias cannot represent it: the fragment stage applies it, no vertex constant, no hardware bias.)
    let plan = c.polygon_offset_plan(Some(&t)).unwrap();
    assert!(plan.hw.is_none());
    assert_eq!(plan.constant, 0.0);
    let f = c.polygon_offset_fragment(&t, None, None).unwrap();
    assert_eq!((f.factor, f.units, f.r, f.clamp), (0.0, 2.0, Some(2f64.powi(-23)), 0.0));
    assert_eq!((f.slope, f.range, f.per_sample), (false, None, false));
    // GL_DEPTH_CLAMP: the fragment stage too (the offset depth clamped to the depth range), no vertex constant.
    c.enable(GL_DEPTH_CLAMP).unwrap();
    assert!(c.polygon_offset_fragment(&t, None, None).is_some());
    let plan = c.polygon_offset_plan(Some(&t)).unwrap();
    assert_eq!(plan.constant, 0.0);
    c.disable(GL_DEPTH_CLAMP).unwrap();
    // A depth range narrower than [0, 1]: the stage maps it (the viewport takes [0, 1], GL clamps the offset depth to
    // [0, 1], not to the range); the slope part alone too (WebGPU would clamp the biased depth to the range).
    c.depth_range(0.25, 0.75);
    let f = c.polygon_offset_fragment(&t, None, None).unwrap();
    assert_eq!(f.range, Some((0.25, 0.75)));
    assert!(!c.depth_range_viewport(Some(&t)));
    c.polygon_offset(1.5, 0.0, 0.0);
    assert!(c.polygon_offset_fragment(&t, None, None).is_some_and(|f| f.factor == 1.5 && f.range.is_some()));
    c.depth_range(0.0, 1.0);
    assert!(c.depth_range_viewport(Some(&t)));
    c.polygon_offset(0.0, 2.0, 0.0);
    // Units 0: the slope part alone is exact in the pipeline.
    c.polygon_offset(1.5, 0.0, 0.0);
    assert!(c.polygon_offset_fragment(&t, None, None).is_none());
    let plan = c.polygon_offset_plan(Some(&t)).unwrap();
    assert_eq!(plan.hw.map(|h| (h.bias, h.slope)), Some((0, 1.5)));
}

#[test]
fn polygon_offset_takes_the_pipeline_bias_where_the_probe_measured_a_constant_step() {
    use super::bias_probe::BiasStep;
    let (mut c, _) = setup();
    c.enable(GL_POLYGON_OFFSET_FILL).unwrap();
    c.draw.offset_draw_mode = GL_TRIANGLES;
    let t = c.draw_render_targets().unwrap();
    let fmt = t.depth.unwrap().format;
    assert!(fmt.as_str().starts_with("depth24plus"));
    let slot = super::bias_probe::format_slot(fmt).unwrap();
    // Units 0: no probe (r * 0 is 0 whatever r).
    c.polygon_offset(1.0, 0.0, 0.0);
    assert!(c.polygon_offset_fragment(&t, None, None).is_none());
    assert_eq!(c.depth_bias_probed.get()[slot], BiasStep::Unprobed);
    // (The null adapter runs nothing: its probe measures no step without submitting, and the emulation stays, r = 2^-23.)
    c.polygon_offset(1.0, 2.0, 0.0);
    assert_eq!(c.polygon_offset_fragment(&t, None, None).map(|f| f.r), Some(Some(2f64.powi(-23))));
    assert_eq!(c.depth_bias_probed.get()[slot], BiasStep::Emulated);
    // A device whose depth24plus bias moves depths by a constant 2 * 2^-24 per unit (D24 unorm): that is GL's r, the pipeline's
    // bias the units themselves.
    let r = 2.0 * 2f64.powi(-24);
    c.depth_bias_probed.set([BiasStep::Native(r); 3]);
    assert!(c.polygon_offset_fragment(&t, None, None).is_none());
    let plan = c.polygon_offset_plan(Some(&t)).unwrap();
    assert_eq!(plan.constant, 0.0);
    assert_eq!(plan.hw, Some(super::pipeline::HwOffset { bias: 2, slope: 1.0, clamp: 0.0 }));
    // The clamp passes through in depth units.
    c.polygon_offset(0.0, -1.0, 0.25);
    assert_eq!(c.polygon_offset_plan(Some(&t)).unwrap().hw, Some(super::pipeline::HwOffset { bias: -1, slope: 0.0, clamp: 0.25 }));
    // Half a unit is no whole bias: the fragment stage, with the same r.
    c.polygon_offset(0.0, 0.5, 0.0);
    assert_eq!(c.polygon_offset_fragment(&t, None, None).map(|f| (f.units, f.r)), Some((0.5, Some(r))));
    // A depth range narrower than [0, 1]: still the fragment stage (GL clamps the offset depth to [0, 1]), with the same r.
    c.polygon_offset(0.0, 2.0, 0.0);
    c.depth_range(0.25, 0.75);
    assert!(c.polygon_offset_fragment(&t, None, None).is_some_and(|f| f.range.is_some() && f.r == Some(r)));
    c.depth_range(0.0, 1.0);
    // The GL_DEPTH_CLAMP emulation (no depth-clip-control) writes the restored depth: the fragment stage, the same r.
    c.enable(GL_DEPTH_CLAMP).unwrap();
    assert!(c.polygon_offset_fragment(&t, None, None).is_some_and(|f| f.r == Some(r)));
    c.disable(GL_DEPTH_CLAMP).unwrap();
    // Polygons drawn as lines: the fragment stage, the same r.
    c.enable(GL_POLYGON_OFFSET_LINE).unwrap();
    c.polygon_mode(GL_FRONT_AND_BACK, GL_LINE).unwrap();
    assert!(c.polygon_offset_fragment(&t, None, None).is_some_and(|f| f.r == Some(r)));
    c.polygon_mode(GL_FRONT_AND_BACK, GL_FILL).unwrap();
    // A device found without a constant step: the emulation with the default r.
    c.depth_bias_probed.set([BiasStep::Emulated; 3]);
    assert_eq!(c.polygon_offset_fragment(&t, None, None).map(|f| f.r), Some(Some(2f64.powi(-23))));
}

#[test]
fn blend_constant_plan_moves_the_other_kind_into_the_shader() {
    let (mut c, _) = setup();
    c.enable(GL_BLEND).unwrap();
    c.blend_color(0.1, 0.2, 0.3, 0.4);
    c.blend_func_separate(GL_CONSTANT_COLOR, GL_CONSTANT_ALPHA, GL_ONE, GL_ONE).unwrap();
    let t = c.draw_render_targets().unwrap();
    let plan = c.blend_constant_plan(Some(&t));
    // The destination factor (alpha) decides the constant; the source factor (color) moves to the shader.
    assert_eq!(plan.constant, [f64::from(0.4f32); 4]);
    let f = &plan.shader_factors[&0];
    assert!((f.f[0] - 0.1).abs() < 1e-6 && (f.f[2] - 0.3).abs() < 1e-6);
}

#[test]
fn primitive_counts() {
    let (c, _) = setup();
    assert_eq!(c.primitives_of(GL_TRIANGLES, 7), 2);
    assert_eq!(c.primitives_of(GL_LINE_LOOP, 2), 1);
    assert_eq!(c.primitives_of(GL_TRIANGLE_STRIP_ADJACENCY, 10), 3);
    assert_eq!(c.primitives_of(GL_LINE_STRIP, 0), 0);
}

#[test]
fn interleaved_attributes_share_one_slot() {
    let (mut c, _) = setup();
    let vs = "#version 450\nlayout(location = 0) in vec2 a;\nlayout(location = 1) in vec2 b;\nout vec4 v;\nvoid main() { v = vec4(a, b); gl_Position = v; }\n";
    let p = program(&mut c, vs, FS);
    c.use_program(p).unwrap();
    let buf = c.draw.vao_stub.as_mut().unwrap().bindings[0].buffer;
    c.draw.vao_stub.as_mut().unwrap().attribs = vec![
        VaoAttrib { enabled: true, size: 2, ty: GL_FLOAT, ..VaoAttrib::default() },
        VaoAttrib { enabled: true, size: 2, ty: GL_FLOAT, relative_offset: 8, binding: 0, ..VaoAttrib::default() },
    ];
    c.draw.vao_stub.as_mut().unwrap().bindings[0] = VaoBinding { buffer: buf, offset: 0, stride: 16, divisor: 0, client: None };
    let vao = c.vao_snapshot();
    let vin = c.vertex_inputs(p, &vao, "test").unwrap();
    assert_eq!(vin.slots.len(), 1);
    assert_eq!(vin.slots[0].layout.attributes.len(), 2);
    assert_eq!(vin.slots[0].layout.attributes[1].offset, 8);
}

#[test]
fn header_layout_carries_draw_parameters() {
    let (mut c, _) = setup();
    c.line_width(2.0).unwrap();
    let h = c.make_header(5, 7, 3, 1, None);
    assert_eq!((h[0], h[1], h[2]), (5, 7, 3));
    assert_eq!(f32::from_bits(h[6] as u32), 2.0);
    assert_eq!(f32::from_bits(h[7] as u32), 1.0);
}

#[test]
fn restart_draws_are_resolved_on_the_cpu() {
    let (mut c, a) = setup();
    let eb = c.create_buffers(1).unwrap()[0];
    let idx: Vec<u8> = [0u16, 1, 2, 0xffff, 0, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
    c.buffer_data(BufRef::Named(eb), idx.len() as i64, Some(&idx), GL_STATIC_DRAW).unwrap();
    c.draw.vao_stub.as_mut().unwrap().element_buffer = eb;
    c.enable(GL_PRIMITIVE_RESTART_FIXED_INDEX).unwrap();
    c.draw_elements(GL_TRIANGLES, 7, GL_UNSIGNED_SHORT, Indices::Offset(0)).unwrap();
    let cmds = submitted(&mut c, &a);
    // Two triangles after the restart is resolved (6 indices as a list).
    assert!(cmds.iter().any(|x| matches!(x, Command::DrawIndexed { index_count: 6, .. })), "{cmds:?}");
}

/// Transform feedback keep ranges: the write-back of a buffer texture mirror skips the texels overlapping them.
#[test]
fn buffer_texture_write_back_skips_kept_ranges() {
    use crate::textures::TexRef;
    let (mut c, a) = test_context();
    let b = c.gen_buffers(1).unwrap()[0];
    c.bind_buffer(GL_ARRAY_BUFFER, b).unwrap();
    c.buffer_data(BufRef::Target(GL_ARRAY_BUFFER), 16, Some(&[0u8; 16]), GL_STATIC_DRAW).unwrap();
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_BUFFER, t).unwrap();
    c.tex_buffer(TexRef::Bound(GL_TEXTURE_BUFFER), GL_R32UI, b, None).unwrap();
    c.sync_buffer_texture(t);
    let _ = submitted(&mut c, &a);
    let mut dst_offsets = |keep: &[(u64, u64)]| {
        c.write_back_buffer_texture(t, keep);
        let cmds = submitted(&mut c, &a);
        cmds.iter().filter_map(|x| if let Command::CopyBufferToBuffer { dst_offset, size, .. } = x { Some((*dst_offset, *size)) } else { None }).collect::<Vec<_>>()
    };
    // Bytes [4, 8) are kept: texel 1 is not written back.
    let kept = dst_offsets(&[(4, 8)]);
    assert!(kept.contains(&(0, 4)) && kept.contains(&(8, 8)), "{kept:?}");
    assert!(!kept.iter().any(|&(o, s)| o <= 4 && o + s > 4 && s <= 8), "{kept:?}");
    // Nothing kept: no copy touches texel 1 alone, the rest goes back.
    let all = dst_offsets(&[]);
    assert!(!all.is_empty());
}

const DRAW_ID_VS: &str = "#version 460\nlayout(location = 0) in vec4 pos;\nout vec4 v;\nvoid main() { v = pos * float(gl_DrawID + 1); gl_Position = pos; }\n";

fn multi_context(vs: &str, fs: &str) -> (Context, std::sync::Arc<gpu::testing::NullAdapter>) {
    let (mut c, a) = test_context();
    let p = program(&mut c, vs, fs);
    c.use_program(p).unwrap();
    let b = c.create_buffers(1).unwrap()[0];
    c.buffer_data(BufRef::Named(b), 3 * 16, Some(&[0u8; 48]), GL_STATIC_DRAW).unwrap();
    let eb = c.create_buffers(1).unwrap()[0];
    let idx: Vec<u8> = [0u16, 1, 2, 2, 1, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
    c.buffer_data(BufRef::Named(eb), idx.len() as i64, Some(&idx), GL_STATIC_DRAW).unwrap();
    c.draw.vao_stub = Some(VaoSnapshot {
        attribs: vec![VaoAttrib { enabled: true, size: 4, ty: GL_FLOAT, ..VaoAttrib::default() }],
        bindings: vec![VaoBinding { buffer: b, offset: 0, stride: 16, divisor: 0, client: None }],
        element_buffer: eb,
        is_default: false,
    });
    (c, a)
}

/// The draws of the multi-draw command after the first are made from the first's plan; their commands (and errors) are
/// those of the same draws made one by one. `replays`: how many of them the plan stands for. `pulled`: the draws are
/// vertex-pulled (they read no vertex buffer range: none fails, and each has a uniform record).
fn check_multi_draw_arrays(vs: &str, fs: &str, replays: u64, pulled: bool) {
    let draws = [(0i64, 3i64), (1, 2), (0, 0), (0, 3), (2, 3), (0, 3)];
    let (mut m, ma) = multi_context(vs, fs);
    let (mut s, sa) = multi_context(vs, fs);
    let first: Vec<i32> = draws.iter().map(|d| d.0 as i32).collect();
    let count: Vec<i32> = draws.iter().map(|d| d.1 as i32).collect();
    m.multi_draw_arrays(GL_TRIANGLES, Some(&first), &count, draws.len() as i32).unwrap();
    for (i, (f, n)) in draws.into_iter().enumerate() {
        let r = s.draw("glMultiDrawArrays", GL_TRIANGLES, DrawOpts { first: f, count: n, draw_id: i as u32, ..DrawOpts::default() });
        s.record(r);
    }
    assert_eq!(m.draw.batch.replays, replays);
    assert!(m.draw.batch.plan.is_none(), "the plan outlives its command");
    m.submit();
    s.submit();
    let (ml, sl) = (ma.submitted(), sa.submitted());
    // (What the draws upload, the slots of the default block with the header's draw id and base instance, as well.)
    let uploads = |l: &[gpu::CommandList]| format!("{:?}", l.iter().flat_map(|x| x.writes.iter()).collect::<Vec<_>>());
    assert_eq!(uploads(&ml), uploads(&sl));
    let (mc, sc): (Vec<Command>, Vec<Command>) = (ml.into_iter().flat_map(|l| l.commands).collect(), sl.into_iter().flat_map(|l| l.commands).collect());
    assert_eq!(format!("{mc:?}"), format!("{sc:?}"));
    assert_eq!(mc.iter().filter(|x| matches!(x, Command::Draw { .. })).count(), if pulled { 5 } else { 4 });
    if pulled {
        // (Pulled draws have the vertex shader fetch from the first vertex: the draw command starts at zero.)
        assert!(mc.iter().all(|x| !matches!(x, Command::Draw { first_vertex, .. } if *first_vertex != 0)));
    } else {
        // The fifth draw reads past the vertex buffer.
        assert_eq!(m.get_error(), GL_INVALID_OPERATION);
        assert_eq!(s.get_error(), GL_INVALID_OPERATION);
    }
    assert_eq!(m.get_error(), GL_NO_ERROR);
    assert_eq!(s.get_error(), GL_NO_ERROR);
}

#[test]
fn multi_draw_arrays_is_made_of_the_first_draws_plan() {
    // (Five draws can be made from the plan: not the first, the draw of no vertices is dropped, the failing one fails.)
    check_multi_draw_arrays(VS, FS, 4, false);
}

#[test]
fn multi_draw_arrays_reading_the_draw_id_has_a_slot_per_draw() {
    // The draws are made from the plan too (a slot of the default block each: the commands are those of separate draws).
    check_multi_draw_arrays(DRAW_ID_VS, FS, 4, false);
}

const FLAT_VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nflat out vec4 v;\nvoid main() { v = pos; gl_Position = pos; }\n";
const FLAT_FS: &str = "#version 450\nflat in vec4 v;\nlayout(location = 0) out vec4 c;\nvoid main() { c = v; }\n";
const FLAT_DRAW_ID_VS: &str = "#version 460\nlayout(location = 0) in vec4 pos;\nflat out vec4 v;\nvoid main() { v = pos * float(gl_DrawID + 1); gl_Position = pos; }\n";

#[test]
fn multi_draw_arrays_of_pulled_draws_has_a_uniform_record_per_draw() {
    // Flat varyings with the default (last vertex) provoking convention: the vertex shader pulls its vertices.
    check_multi_draw_arrays(FLAT_VS, FLAT_FS, 4, true);
}

#[test]
fn multi_draw_arrays_of_pulled_draws_reading_the_draw_id_has_both_slots_per_draw() {
    check_multi_draw_arrays(FLAT_DRAW_ID_VS, FLAT_FS, 4, true);
}

/// (The element-buffer variant of [`check_multi_draw_arrays`]: a pulled draw reads its indices by the offset in its
/// uniform record.)
fn check_multi_draw_elements(vs: &str, fs: &str, pulled: bool) {
    let draws = [(3i32, 0u64), (3, 6), (0, 0), (3, 0)];
    let (mut m, ma) = multi_context(vs, fs);
    let (mut s, sa) = multi_context(vs, fs);
    let count: Vec<i32> = draws.iter().map(|d| d.0).collect();
    let indices: Vec<Indices> = draws.iter().map(|d| Indices::Offset(d.1)).collect();
    m.multi_draw_elements("glMultiDrawElements", GL_TRIANGLES, &count, GL_UNSIGNED_SHORT, &indices, 4, None).unwrap();
    for (i, (n, o)) in draws.into_iter().enumerate() {
        let r = s.draw("glMultiDrawElements", GL_TRIANGLES, DrawOpts { draw_id: i as u32, ..DrawOpts::elements(i64::from(n), GL_UNSIGNED_SHORT, Indices::Offset(o), 1) });
        s.record(r);
    }
    assert_eq!(m.draw.batch.replays, 2);
    m.submit();
    s.submit();
    let (ml, sl) = (ma.submitted(), sa.submitted());
    let uploads = |l: &[gpu::CommandList]| format!("{:?}", l.iter().flat_map(|x| x.writes.iter()).collect::<Vec<_>>());
    assert_eq!(uploads(&ml), uploads(&sl));
    let (mc, sc): (Vec<Command>, Vec<Command>) = (ml.into_iter().flat_map(|l| l.commands).collect(), sl.into_iter().flat_map(|l| l.commands).collect());
    assert_eq!(format!("{mc:?}"), format!("{sc:?}"));
    let drawn = if pulled { mc.iter().filter(|x| matches!(x, Command::Draw { .. })).count() } else { mc.iter().filter(|x| matches!(x, Command::DrawIndexed { .. })).count() };
    assert_eq!(drawn, 3);
    assert_eq!(m.get_error(), GL_NO_ERROR);
}

#[test]
fn multi_draw_elements_is_made_of_the_first_draws_plan() {
    check_multi_draw_elements(VS, FS, false);
}

#[test]
fn multi_draw_elements_of_pulled_draws_reads_its_indices_by_the_record() {
    check_multi_draw_elements(FLAT_VS, FLAT_FS, true);
}

#[test]
fn a_plan_does_not_outlive_a_submit() {
    let (mut c, _a) = multi_context(VS, FS);
    let first = c.batch_begin();
    c.draw_arrays(GL_TRIANGLES, 0, 3).unwrap();
    assert!(c.draw.batch.plan.is_some());
    c.submit();
    c.draw_arrays(GL_TRIANGLES, 0, 3).unwrap();
    assert_eq!(c.draw.batch.replays, 0);
    c.batch_end(first);
    assert!(c.draw.batch.plan.is_none());
}

const BLOCK_FS: &str = "#version 450\nlayout(std140, binding = 0) uniform A { vec4 a; };\nlayout(std140, binding = 1) uniform B { vec4 b; };\nlayout(std140, binding = 2) uniform C { vec4 k; };\nin vec4 v;\nlayout(location = 0) out vec4 c;\nvoid main() { c = v + a + b + k; }\n";
const STORAGE_FS: &str = "#version 450\nlayout(std430, binding = 0) readonly buffer S { vec4 d[4]; };\nin vec4 v;\nlayout(location = 0) out vec4 c;\nvoid main() { c = v + d[1]; }\n";

fn api_bind_range(c: &mut Context, target: GLenum, index: u32, buffer: u32, offset: i64, size: i64) {
    c.begin_gl_command(false);
    let r = c.bind_buffer_range(target, index, buffer, offset, size);
    c.record(r.clone());
    c.end_gl_command();
    r.unwrap();
}

/// The (group, dynamic offsets) the fragment group (index 1) was set to, per draw.
fn fragment_groups(cmds: &[Command]) -> Vec<(gpu::BindGroupId, Vec<u32>)> {
    cmds.iter()
        .filter_map(|x| match x {
            Command::SetBindGroup { index: 1, group, dynamic_offsets } => Some((*group, dynamic_offsets.clone())),
            _ => None,
        })
        .collect()
}

#[test]
fn uniform_block_ranges_at_other_offsets_share_one_bind_group() {
    let (mut c, a) = setup();
    let p = program(&mut c, VS, BLOCK_FS);
    c.use_program(p).unwrap();
    let ubo = c.create_buffers(1).unwrap()[0];
    c.buffer_data(BufRef::Named(ubo), 2048, Some(&[0u8; 2048]), GL_DYNAMIC_DRAW).unwrap();
    for i in 0..3 {
        api_bind_range(&mut c, GL_UNIFORM_BUFFER, 0, ubo, 256 * i, 256);
        api_bind_range(&mut c, GL_UNIFORM_BUFFER, 1, ubo, 1024 + 256 * i, 256);
        api_bind_range(&mut c, GL_UNIFORM_BUFFER, 2, ubo, 1536, 256);
        api_draw(&mut c);
    }
    let groups = fragment_groups(&submitted(&mut c, &a));
    assert_eq!(groups.len(), 3);
    // The blocks of bindings 0 and 1 have dynamic offsets (the pipeline layout has room for two per stage); the
    // block of binding 2 is bound at its offset, which does not change here.
    assert_eq!(groups.iter().map(|g| g.1.clone()).collect::<Vec<_>>(), [vec![0, 1024], vec![256, 1280], vec![512, 1536]]);
    assert!(groups.iter().all(|g| g.0 == groups[0].0));
    assert_eq!(c.get_error(), GL_NO_ERROR);
}

#[test]
fn a_block_beyond_the_dynamic_buffer_budget_is_bound_at_its_offset() {
    let (mut c, a) = setup();
    let p = program(&mut c, VS, BLOCK_FS);
    c.use_program(p).unwrap();
    let ubo = c.create_buffers(1).unwrap()[0];
    c.buffer_data(BufRef::Named(ubo), 2048, Some(&[0u8; 2048]), GL_DYNAMIC_DRAW).unwrap();
    for i in 0..2 {
        api_bind_range(&mut c, GL_UNIFORM_BUFFER, 0, ubo, 0, 256);
        api_bind_range(&mut c, GL_UNIFORM_BUFFER, 1, ubo, 256, 256);
        api_bind_range(&mut c, GL_UNIFORM_BUFFER, 2, ubo, 512 + 256 * i, 256);
        api_draw(&mut c);
    }
    let groups = fragment_groups(&submitted(&mut c, &a));
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].1, [0, 256]);
    assert_eq!(groups[1].1, [0, 256]);
    assert_ne!(groups[0].0, groups[1].0);
}

#[test]
fn storage_block_ranges_at_other_offsets_share_one_bind_group() {
    let (mut c, a) = setup();
    let p = program(&mut c, VS, STORAGE_FS);
    c.use_program(p).unwrap();
    let ssbo = c.create_buffers(1).unwrap()[0];
    c.buffer_data(BufRef::Named(ssbo), 2048, Some(&[0u8; 2048]), GL_DYNAMIC_DRAW).unwrap();
    for i in 0..3 {
        api_bind_range(&mut c, GL_SHADER_STORAGE_BUFFER, 0, ssbo, 256 * i, 256);
        api_draw(&mut c);
    }
    let groups = fragment_groups(&submitted(&mut c, &a));
    assert_eq!(groups.iter().map(|g| g.1.clone()).collect::<Vec<_>>(), [vec![0], vec![256], vec![512]]);
    assert!(groups.iter().all(|g| g.0 == groups[0].0));
    assert_eq!(c.get_error(), GL_NO_ERROR);
}

#[test]
fn a_block_of_another_buffer_is_another_bind_group() {
    let (mut c, a) = setup();
    let p = program(&mut c, VS, STORAGE_FS);
    c.use_program(p).unwrap();
    let ssbos = c.create_buffers(2).unwrap();
    for &b in &ssbos {
        c.buffer_data(BufRef::Named(b), 2048, Some(&[0u8; 2048]), GL_DYNAMIC_DRAW).unwrap();
        api_bind_range(&mut c, GL_SHADER_STORAGE_BUFFER, 0, b, 256, 256);
        api_draw(&mut c);
    }
    let groups = fragment_groups(&submitted(&mut c, &a));
    assert_eq!(groups.len(), 2);
    assert_ne!(groups[0].0, groups[1].0);
    assert_eq!(groups[0].1, [256]);
    assert_eq!(groups[1].1, [256]);
}

/// The commands of `n` GPU-written array draws (a command buffer the CPU does not know the contents of), and how many of the
/// draws were made from the first one's plan.
fn gpu_written_multi_draw(n: i32) -> (Vec<Command>, u64) {
    let (mut c, a) = multi_context(VS, FS);
    let cmd = c.create_buffers(1).unwrap()[0];
    let bytes = vec![0u8; 16 * n as usize];
    c.buffer_data(BufRef::Named(cmd), bytes.len() as i64, Some(&bytes), GL_DYNAMIC_DRAW).unwrap();
    c.bind_buffer(GL_DRAW_INDIRECT_BUFFER, cmd).unwrap();
    c.buffer_written_by_gpu(cmd);
    c.multi_draw_arrays_indirect(GL_TRIANGLES, super::commands::IndirectSrc::Offset(0), n, 0).unwrap();
    assert_eq!(c.get_error(), GL_NO_ERROR);
    let replays = c.draw.batch.replays;
    (submitted(&mut c, &a), replays)
}

#[test]
fn gpu_written_multi_draws_are_patched_by_one_compute_pass_before_their_one_render_pass() {
    let (commands, replays) = gpu_written_multi_draw(6);
    assert_eq!(replays, 5, "every draw after the first is made from its plan");
    let at = |f: fn(&Command) -> bool| commands.iter().position(f);
    let count = |f: fn(&Command) -> bool| commands.iter().filter(|x| f(x)).count();
    assert_eq!(count(|x| matches!(x, Command::BeginRenderPass(_))), 1, "the draws share a pass");
    assert_eq!(count(|x| matches!(x, Command::DrawIndirect { .. })), 6);
    assert_eq!(count(|x| matches!(x, Command::BeginComputePass)), 1, "one patch pass");
    // (The first draw also has the header of its default block patched, the others of a vertex stage that reads none have not: two shapes.)
    assert_eq!(count(|x| matches!(x, Command::Dispatch { .. })), 2, "the records of a shape are one dispatch");
    assert!(at(|x| matches!(x, Command::Dispatch { .. })).unwrap() < at(|x| matches!(x, Command::BeginRenderPass(_))).unwrap(), "the patches run before the draws read their arguments");
    // (Every draw reads its own arguments: all the offsets differ.)
    let mut offsets: Vec<u64> = commands.iter().filter_map(|x| if let Command::DrawIndirect { offset, .. } = x { Some(*offset) } else { None }).collect();
    offsets.sort_unstable();
    offsets.dedup();
    assert_eq!(offsets.len(), 6);
}

#[test]
fn a_patch_group_grows_within_the_pass_when_the_draws_outnumber_its_records() {
    let (commands, replays) = gpu_written_multi_draw(300);
    assert_eq!(replays, 299);
    let dispatches: Vec<u32> = commands.iter().filter_map(|x| if let Command::Dispatch { x, .. } = x { Some(*x) } else { None }).collect();
    assert_eq!(commands.iter().filter(|x| matches!(x, Command::BeginRenderPass(_))).count(), 1);
    assert_eq!(commands.iter().filter(|x| matches!(x, Command::DrawIndirect { .. })).count(), 300);
    assert!(dispatches.len() <= 4, "groups double: {dispatches:?}");
    assert!(dispatches.iter().map(|&x| u64::from(x) * 64).sum::<u64>() >= 300, "every draw has a record: {dispatches:?}");
}

const FLAT_BASE_INSTANCE_VS: &str = "#version 460\nlayout(location = 0) in vec4 pos;\nflat out vec4 v;\nvoid main() { v = pos * float(gl_BaseInstance + 1); gl_Position = pos; }\n";

/// `n` GPU-written indexed draws of a vertex-pulled stage reading the base instance, with `pad` bytes of the arena used before
/// them: the commands of every submission the arena rollovers split the command into.
fn gpu_written_pulled_multi_draw_lists(n: i32, pad: usize) -> Vec<Vec<Command>> {
    let (mut c, a) = multi_context(FLAT_BASE_INSTANCE_VS, FLAT_FS);
    let cmd = c.create_buffers(1).unwrap()[0];
    let bytes = vec![0u8; 20 * n as usize];
    c.buffer_data(BufRef::Named(cmd), bytes.len() as i64, Some(&bytes), GL_DYNAMIC_DRAW).unwrap();
    c.bind_buffer(GL_DRAW_INDIRECT_BUFFER, cmd).unwrap();
    c.buffer_written_by_gpu(cmd);
    if pad > 0 {
        c.stream.arena_alloc(pad, 1).unwrap();
    }
    c.multi_draw_elements_indirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, super::commands::IndirectSrc::Offset(0), n, 0).unwrap();
    assert_eq!(c.get_error(), GL_NO_ERROR);
    c.submit();
    a.submitted().into_iter().map(|l| l.commands).collect()
}

/// (Draws, render passes, compute passes) of a submission.
fn submission_shape(l: &[Command]) -> (usize, usize, usize) {
    let is_draw = |x: &Command| matches!(x, Command::DrawIndexedIndirect { .. } | Command::DrawIndirect { .. } | Command::Draw { .. } | Command::DrawIndexed { .. });
    (
        l.iter().filter(|x| is_draw(x)).count(),
        l.iter().filter(|x| matches!(x, Command::BeginRenderPass(_))).count(),
        l.iter().filter(|x| matches!(x, Command::BeginComputePass)).count(),
    )
}

#[test]
fn gpu_written_multi_draws_across_arena_rollovers_keep_every_draw() {
    let n = 6000;
    let shapes: Vec<(usize, usize, usize)> = gpu_written_pulled_multi_draw_lists(n, 0).iter().map(|l| submission_shape(l)).collect();
    assert_eq!(shapes.iter().map(|s| s.0).sum::<usize>(), n as usize, "(draws, render passes, compute passes) of each submission: {shapes:?}");
}

/// A submission between the pull record of a draw and the draw (the arena was nearly full when it began) would leave the
/// record, and the patch that fills it, in the submission before: the draw would read a record nobody wrote. The patches of
/// the draws of a submission are all in the compute pass before its render pass, wherever the arena fills.
#[test]
fn gpu_written_multi_draws_never_submit_between_the_pull_record_and_the_draw() {
    let mut bad = Vec::new();
    for pad in (0..2048).step_by(32) {
        let lists = gpu_written_pulled_multi_draw_lists(2600, pad);
        let shapes: Vec<(usize, usize, usize)> = lists.iter().map(|l| submission_shape(l)).collect();
        assert_eq!(shapes.iter().map(|s| s.0).sum::<usize>(), 2600);
        if shapes.iter().any(|s| s.2 != s.1) {
            bad.push((pad, shapes));
        }
    }
    assert!(bad.is_empty(), "(pad, [(draws, render passes, compute passes)]) with a compute pass besides the one before each render pass: {bad:?}");
}

const BASE_INSTANCE_VS: &str = "#version 460\nlayout(location = 0) in vec4 pos;\nout vec4 v;\nvoid main() { v = pos * float(gl_BaseInstance + 1); gl_Position = pos; }\n";

#[test]
fn gpu_written_indexed_multi_draws_of_a_stage_reading_the_base_instance_are_made_from_the_plan() {
    let (mut c, a) = multi_context(BASE_INSTANCE_VS, FS);
    let cmd = c.create_buffers(1).unwrap()[0];
    let bytes = vec![0u8; 20 * 6];
    c.buffer_data(BufRef::Named(cmd), bytes.len() as i64, Some(&bytes), GL_DYNAMIC_DRAW).unwrap();
    c.bind_buffer(GL_DRAW_INDIRECT_BUFFER, cmd).unwrap();
    c.buffer_written_by_gpu(cmd);
    c.multi_draw_elements_indirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, super::commands::IndirectSrc::Offset(0), 6, 0).unwrap();
    assert_eq!(c.get_error(), GL_NO_ERROR);
    assert_eq!(c.draw.batch.replays, 5);
    let commands = submitted(&mut c, &a);
    let count = |f: fn(&Command) -> bool| commands.iter().filter(|x| f(x)).count();
    assert_eq!(count(|x| matches!(x, Command::BeginRenderPass(_))), 1);
    assert_eq!(count(|x| matches!(x, Command::DrawIndexedIndirect { .. })), 6);
    assert_eq!(count(|x| matches!(x, Command::BeginComputePass)), 1);
    // (One dispatch of the records of the six draws: each patches its slot's header and its arguments.)
    assert_eq!(count(|x| matches!(x, Command::Dispatch { .. })), 1);
    // (The groups the render pass binds: the patch pass before it binds its own.)
    let pass = commands.iter().position(|x| matches!(x, Command::BeginRenderPass(_))).unwrap();
    let slots: Vec<&Vec<u32>> = commands[pass..].iter().filter_map(|x| if let Command::SetBindGroup { index: 0, dynamic_offsets, .. } = x { Some(dynamic_offsets) } else { None }).collect();
    assert_eq!(slots.len(), 6, "a slot of its own for every draw");
}

#[test]
fn occlusion_queries_between_draws_keep_the_pass_and_bracket_only_their_draws() {
    let (mut c, a) = setup();
    let q = c.gen_queries(2).unwrap();
    api_draw(&mut c);
    for &id in &q {
        c.begin_query(GL_SAMPLES_PASSED, 0, id, "glBeginQuery").unwrap();
        api_draw(&mut c);
        c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
        api_draw(&mut c);
    }
    // (A clear inside a query is not counted: the slot ends before it.)
    c.begin_query(GL_SAMPLES_PASSED, 0, q[0], "glBeginQuery").unwrap();
    api_draw(&mut c);
    c.clear(GL_COLOR_BUFFER_BIT).unwrap();
    api_draw(&mut c);
    c.end_query(GL_SAMPLES_PASSED, 0, "glEndQuery").unwrap();
    c.submit();
    let lists = a.submitted();
    let cmds: Vec<Command> = lists.iter().flat_map(|l| l.commands.clone()).collect();
    let passes = cmds.iter().filter(|x| matches!(x, Command::BeginRenderPass(_))).count();
    // (The first pass has no query set yet: the first query begins the one that goes on to the end, but for the clear
    // and the submissions `TWILIGHT_SUBMIT_US` makes at the start of a pass, which depend on timing.)
    let submits = lists.iter().filter(|l| l.commands.iter().any(|x| matches!(x, Command::BeginRenderPass(_)))).count();
    assert!(passes <= 3 + submits.saturating_sub(1), "{passes} passes in {submits} submissions: {cmds:?}");
    let mut open = false;
    let mut counted = Vec::new();
    for x in &cmds {
        match x {
            Command::BeginOcclusionQuery(_) => {
                assert!(!open, "{cmds:?}");
                open = true;
            }
            Command::EndOcclusionQuery => {
                assert!(open, "{cmds:?}");
                open = false;
            }
            Command::Draw { .. } => counted.push(open),
            Command::EndRenderPass => assert!(!open, "{cmds:?}"),
            _ => {}
        }
    }
    // Each api_draw draws once; the clear may draw a quad, which must not be counted.
    let counted_draws = counted.iter().filter(|&&o| o).count();
    assert_eq!(counted_draws, 4, "{counted:?} {cmds:?}");
    assert_eq!(cmds.iter().filter(|x| matches!(x, Command::BeginOcclusionQuery(_))).count(), 4, "{cmds:?}");
}

/// With per-draw records (`stages::DefaultSlot`) a uniform update writes another record of the bound window: the draws
/// differ in their first instance, and the vertex group is set once.
#[test]
fn uniform_update_writes_another_record_of_the_window() {
    let (mut c, a) = setup();
    c.draw.draw_records = true;
    let p = program(&mut c, "#version 450\nlayout(location = 0) uniform vec4 u; layout(location = 0) in vec4 pos; out vec4 v; void main() { v = pos + u; gl_Position = pos; }\n", FS);
    c.use_program(p).unwrap();
    let loc = c.get_uniform_location(p, "u").unwrap();
    api_draw(&mut c);
    api_draw(&mut c);
    assert!(c.draw.single_plan.is_some());
    c.begin_gl_command(true);
    c.uniform(loc, 1, crate::programs::uniforms::UniformValues::F32(&[1.0, 0.0, 0.0, 0.0]), 4, "test uniform").unwrap();
    c.record(Ok(()));
    c.end_gl_command();
    api_draw(&mut c);
    let cmds = submitted(&mut c, &a);
    let firsts: Vec<u32> = cmds.iter().filter_map(|x| match x {
        Command::Draw { first_instance, instance_count: 1, .. } => Some(*first_instance),
        _ => None,
    }).collect();
    assert_eq!(firsts.len(), 3, "{cmds:?}");
    assert_eq!(firsts[0], firsts[1], "unchanged uniforms: the same record");
    assert_ne!(firsts[1], firsts[2], "new uniforms: another record");
    let sets = cmds.iter().filter(|x| matches!(x, Command::SetBindGroup { index: 0, .. })).count();
    assert_eq!(sets, 1, "one window: the vertex group is set once");
}

#[test]
fn the_pooled_draw_check_is_remembered_until_a_plan_breaking_command() {
    let (mut c, _a) = setup();
    // A draw outside an API command scope remembers nothing (no command boundary guards the answer).
    c.draw_arrays(GL_TRIANGLES, 0, 3).unwrap();
    assert_eq!(c.draw.pool_free, None);
    api_draw(&mut c);
    let key = (c.programs.current_program, c.programs.current_pipeline);
    assert_eq!(c.draw.pool_free, Some(key), "no pools, no misaligned bindings: remembered");
    // Draws and default-uniform setters keep it; the next draw answers from it.
    c.begin_gl_command(true);
    assert!(!c.draw_needs_pools());
    assert_eq!(c.draw.pool_free, Some(key));
    c.end_gl_command();
    // Any other command (a bind, a link) may change the answer: dropped before it runs.
    c.begin_gl_command(false);
    assert_eq!(c.draw.pool_free, None);
    c.end_gl_command();
    // Nested draws (inside a draw command) neither use nor set it.
    c.begin_gl_command(true);
    c.draw.api_depth += 1;
    assert!(!c.draw_needs_pools());
    assert_eq!(c.draw.pool_free, None);
    c.draw.api_depth -= 1;
    c.end_gl_command();
}
