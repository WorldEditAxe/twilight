//! The passes `geometry_modules` and `geometry_pass` generate for the glslang-built geometry fixtures.

mod common;

use std::collections::HashMap;

use vk_shader::{
    geometry_pass, FragmentRate, GeometryDraw, GeometryInput, GeometryIn, GeometryOut, IndexKind, PullPolygon, PullPrim, PulledConfig, PulledInput, Stage, StageRef,
};

use common::{geometry, words};

#[test]
fn a_triangle_geometry_shader_makes_a_cache_and_a_geometry_pass() {
    let (m, _, _, _, _, _) = geometry("tri.vert", "tri.geom");
    let l = m.layout;
    assert_eq!((l.facts.input, l.facts.output, l.facts.max_vertices, l.facts.invocations), (GeometryIn::Triangles, GeometryOut::TriangleStrip, 3, 1));
    // A cached vertex: position, point size, the color the geometry shader reads.
    assert_eq!(l.cache_stride, 5 + 4);
    // An emitted vertex: the cached-record header (21 words), the color, the primitive id, layer, viewport and shading rate.
    assert_eq!(l.record_stride, 21 + 4 + 4);
    // One triangle per strip of three vertices.
    assert_eq!(l.indices_per_invocation, 3);
    for k in IndexKind::ALL {
        let c = m.cache_for(k);
        assert!(c.wgsl.contains("@compute"), "{k:?}");
        assert!(!c.wgsl.contains("_u._w_"), "{k:?}");
    }
}

#[test]
fn the_geometry_pass_reads_the_cache_and_writes_records_and_indices() {
    let (_, vw, gw, attribs, vm, gm) = geometry("tri.vert", "tri.geom");
    let spec = HashMap::new();
    let input = GeometryInput {
        vs: StageRef { words: &vw, entry: "main", spec: &spec, robust: Default::default() },
        gs: StageRef { words: &gw, entry: "main", spec: &spec, robust: Default::default() },
        vs_map: &vm,
        gs_map: &gm,
        attribs: &attribs,
        slots: attribs.len() as u32,
        extra_group: 1,
    };
    let p = geometry_pass(&input, GeometryDraw::Triangles, true).unwrap();
    assert!(p.wgsl.contains("@compute"), "{}", p.wgsl);
    assert!(p.wgsl.contains("fn vk_main("), "{}", p.wgsl);
    assert!(p.wgsl.contains("_wgo") && p.wgsl.contains("_wvc") && p.wgsl.contains("_wgi"), "{}", p.wgsl);
    assert!(!p.wgsl.contains("_u._w_"), "{}", p.wgsl);
    // A strip draw reads its triangles by the strip's alternating order.
    let s = geometry_pass(&input, GeometryDraw::TriangleStrip, false).unwrap();
    assert!(s.wgsl.contains("array<u32, 3>(p + 1u, p, p + 2u)"), "{}", s.wgsl);
}

#[test]
fn a_geometry_shader_reads_the_view_the_draw_renders() {
    let (_, vw, gw, attribs, vm, gm) = geometry("tri.vert", "view_viewport.geom");
    let spec = HashMap::new();
    let input = GeometryInput {
        vs: StageRef { words: &vw, entry: "main", spec: &spec, robust: Default::default() },
        gs: StageRef { words: &gw, entry: "main", spec: &spec, robust: Default::default() },
        vs_map: &vm,
        gs_map: &gm,
        attribs: &attribs,
        slots: attribs.len() as u32,
        extra_group: 1,
    };
    let p = geometry_pass(&input, GeometryDraw::Triangles, true).unwrap();
    assert!(p.wgsl.contains("gl_ViewIndex = select(0i, vk_state.layer, (vk_state.frag & 536870912u) != 0u);"), "{}", p.wgsl);
    assert!(!p.wgsl.contains("spvBuiltin4440"), "{}", p.wgsl);
}

#[test]
fn lines_and_points_shaders_have_their_own_index_counts() {
    let (m, ..) = geometry("tri.vert", "lines.geom");
    assert_eq!((m.layout.facts.input, m.layout.facts.output), (GeometryIn::Lines, GeometryOut::LineStrip));
    assert_eq!(m.layout.indices_per_invocation, 6);
    let (m, ..) = geometry("tri.vert", "points.geom");
    assert_eq!((m.layout.facts.input, m.layout.facts.output), (GeometryIn::Points, GeometryOut::Points));
    assert_eq!(m.layout.indices_per_invocation, 2);
    assert!(m.layout.facts.writes_layer);
}

/// The configuration of a draw of triangles whose vertices are the records a geometry pass wrote.
fn records_config() -> PulledConfig {
    PulledConfig {
        prim: PullPrim::Triangles,
        polygon: PullPolygon::Fill,
        index: IndexKind::U32,
        provoking_last: false,
        unrotate_list: false,
        face: None,
        attribs: Vec::new(),
        slots: 0,
        cache: true,
        cull: false,
        large_points: false,
        wide_lines: false,
        line_style: Default::default(),
        stipple: false,
        adjacency: false,
        conservative: false,
    }
}

#[test]
fn the_draw_reads_the_records_through_the_index_list() {
    let (_, _, gw, _, _, gm) = geometry("tri.vert", "tri.geom");
    let spec = HashMap::new();
    let cfg = records_config();
    let m = vk_shader::pulled_module(&PulledInput { stage: Stage::Geometry, vs: StageRef { words: &gw, entry: "main", spec: &spec, robust: Default::default() }, map: &gm, extra_group: 1 }, &cfg).unwrap();
    assert!(m.wgsl.contains("@vertex"), "{}", m.wgsl);
    assert!(m.wgsl.contains("_wib"), "{}", m.wgsl);
    assert!(m.wgsl.contains("_wvcache"), "{}", m.wgsl);
    // The record is 21 + 4 + 4 words.
    assert!(m.wgsl.contains("* 29u"), "{}", m.wgsl);
    assert_eq!(m.extras.len(), 3);
    let _ = words("tri.geom");
}

#[test]
fn an_hlsl_geometry_shader_reads_its_positions_outside_a_block() {
    let (m, vw, gw, attribs, vm, gm) = geometry("tri.vert", "position.geom");
    assert_eq!((m.layout.facts.input, m.layout.facts.output), (GeometryIn::Triangles, GeometryOut::TriangleStrip));
    let spec = HashMap::new();
    let input = GeometryInput {
        vs: StageRef { words: &vw, entry: "main", spec: &spec, robust: Default::default() },
        gs: StageRef { words: &gw, entry: "main", spec: &spec, robust: Default::default() },
        vs_map: &vm,
        gs_map: &gm,
        attribs: &attribs,
        slots: attribs.len() as u32,
        extra_group: 1,
    };
    let p = geometry_pass(&input, GeometryDraw::TriangleStrip, true).unwrap();
    // The positions come from the cache into `gl_in`, where the shader reads them.
    assert!(p.wgsl.contains("let v48 = gl_in[0].gl_Position;"), "{}", p.wgsl);
    assert!(p.wgsl.contains("gl_in[2].gl_Position = vec4<f32>(bitcast<f32>(_wvc["), "{}", p.wgsl);
}

#[test]
fn a_geometry_shader_after_tessellation_reads_the_evaluated_vertices() {
    let (m, pass) = common::tess_geometry("tri.tesc", "tri.tese", "tri.geom");
    assert_eq!((m.layout.facts.input, m.layout.facts.output), (GeometryIn::Triangles, GeometryOut::TriangleStrip));
    assert_eq!(m.draw, GeometryDraw::Triangles);
    // A patch has a vertex slot for every corner of the triangles it generates at the level limit.
    assert!(m.per_patch >= 3 && m.per_patch % 3 == 0, "{}", m.per_patch);
    // The cached vertex is the evaluation shader's outputs and a validity word after them.
    assert_eq!(m.layout.cache_stride, 5 + 4 + 1);
    // The evaluation shader writes a record per slot, marked valid with the patch number + 1.
    assert!(m.capture.wgsl.contains("@compute") && m.capture.wgsl.contains("_wtc"), "{}", m.capture.wgsl);
    assert!(m.capture.wgsl.contains("fn vk_main("), "{}", m.capture.wgsl);
    // The geometry pass skips the slots a patch did not use, and reads the patch number as the primitive id.
    assert!(pass.wgsl.contains("_wgp.dead"), "{}", pass.wgsl);
    assert!(pass.wgsl.contains("fn vk_main("), "{}", pass.wgsl);
}

#[test]
fn the_primitives_a_geometry_shader_reads_follow_the_tessellation() {
    let (m, _) = common::tess_geometry("tri.tesc", "points.tese", "points.geom");
    assert_eq!((m.draw, m.layout.facts.input), (GeometryDraw::Points, GeometryIn::Points));
    assert_eq!(m.per_patch, 3169, "points of a triangle patch at the level limit");
}

#[test]
#[should_panic(expected = "input primitive")]
fn a_geometry_shader_must_read_what_the_tessellation_generates() {
    common::tess_geometry("tri.tesc", "tri.tese", "points.geom");
}

fn params(output: GeometryOut, max_vertices: u32, ipi: u32, streams: u32) -> vk_shader::GeometryParams {
    use vk_shader::{GeometryFacts, GeometryLayout, GeometryParams};
    let facts = GeometryFacts { input: GeometryIn::Points, output, max_vertices, invocations: 2, streams, writes_layer: false, writes_viewport: false };
    GeometryParams { count: 5, prims: 5, instances: 3, layout: GeometryLayout { facts, cache_stride: 5, record_stride: 28, indices_per_invocation: ipi } }
}

#[test]
fn the_index_lists_of_the_vertex_streams_follow_stream_0_each_at_a_256_byte_boundary() {
    // 5 primitives x 2 invocations x 3 instances = 30 invocations, 6 index entries each.
    let p = params(GeometryOut::TriangleStrip, 4, 6, 3);
    assert_eq!(p.total(), 30);
    assert_eq!(p.indices(), 180);
    assert_eq!(p.records(), 30 * 4 + 1);
    assert_eq!(p.stream_base(0), 0);
    // (64 words = 256 bytes)
    assert_eq!(p.stream_base(1), 192);
    assert_eq!(p.stream_base(2), 384);
    assert_eq!(p.index_words(), 384 + 180);
    // Every stream has the output primitive of the shader: the lists are all the same size.
    let points = params(GeometryOut::Points, 4, 4, 2);
    assert_eq!(points.indices(), 120);
    assert_eq!(points.stream_base(1), 128);
    assert_eq!(points.index_words(), 128 + 120);
    // One stream: only stream 0's list.
    let one = params(GeometryOut::LineStrip, 3, 4, 1);
    assert_eq!(one.index_words(), one.indices());
}

#[test]
fn the_geometry_uniform_carries_the_stream_bases() {
    let p = params(GeometryOut::TriangleStrip, 4, 6, 3);
    let u: Vec<u32> = vk_shader::geometry_uniform(&p).chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    // count, prims, instances, total, dead record, then the lists of streams 1 to 3 (0 for a stream the shader lacks).
    assert_eq!(&u[..8], &[5, 5, 3, 30, 30 * 4, 192, 384, 0]);
    assert_eq!(u.len(), 12);
}

#[test]
fn the_primitive_rate_of_a_geometry_shader_goes_through_the_records_to_the_draw() {
    let (m, vw, gw, attribs, vm, mut gm) = geometry("tri.vert", "fragment_rate.geom");
    assert_eq!(m.layout.record_stride, 21 + 4 + 4);
    let spec = HashMap::new();
    let input = GeometryInput {
        vs: StageRef { words: &vw, entry: "main", spec: &spec, robust: Default::default() },
        gs: StageRef { words: &gw, entry: "main", spec: &spec, robust: Default::default() },
        vs_map: &vm,
        gs_map: &gm,
        attribs: &attribs,
        slots: attribs.len() as u32,
        extra_group: 1,
    };
    // The geometry pass stores the rate the shader wrote with the vertex it emits.
    let p = geometry_pass(&input, GeometryDraw::Triangles, true).unwrap();
    assert!(p.wgsl.contains("bitcast<u32>(gl_PrimitiveShadingRateEXT)"), "{}", p.wgsl);
    // The draw takes it from the record into the flat varying the fragment shader reads.
    gm.fsr = Some(FragmentRate { primitive_varying: Some(3), attachment: None, density: None });
    let cfg = PulledConfig {
        prim: PullPrim::Triangles,
        polygon: PullPolygon::Fill,
        index: IndexKind::U32,
        provoking_last: false,
        unrotate_list: false,
        face: None,
        attribs: Vec::new(),
        slots: 0,
        cache: true,
        cull: false,
        large_points: false,
        wide_lines: false,
        line_style: Default::default(),
        stipple: false,
        adjacency: false,
        conservative: false,
    };
    let d = vk_shader::pulled_module(&PulledInput { stage: Stage::Geometry, vs: StageRef { words: &gw, entry: "main", spec: &spec, robust: Default::default() }, map: &gm, extra_group: 1 }, &cfg).unwrap();
    assert!(d.wgsl.contains("@location(3) @interpolate(flat) _wprr: u32"), "{}", d.wgsl);
    assert!(d.wgsl.contains("_wo._wprr = v._wgr;"), "{}", d.wgsl);
}

#[test]
fn a_geometry_shader_reading_past_its_input_array_reads_the_last_vertex() {
    // The CTS transform_feedback.simple.query shader of vertex stream 1 reads in0[1] of the one-element input array of a point
    // list. WGSL rejects the constant index out of range (and, with the pass, every draw of the pipeline).
    let (_, vw, gw, attribs, vm, gm) = geometry("tri.vert", "xfb_stream_oob.geom");
    let spec = HashMap::new();
    let input = GeometryInput {
        vs: StageRef { words: &vw, entry: "main", spec: &spec, robust: Default::default() },
        gs: StageRef { words: &gw, entry: "main", spec: &spec, robust: Default::default() },
        vs_map: &vm,
        gs_map: &gm,
        attribs: &attribs,
        slots: attribs.len() as u32,
        extra_group: 1,
    };
    let p = geometry_pass(&input, GeometryDraw::Points, true).unwrap();
    assert!(p.wgsl.contains("var<private> in0_"), "{}", p.wgsl);
    let read = p.wgsl.lines().find(|l| l.contains("= in0_")).unwrap_or_else(|| panic!("{}", p.wgsl));
    assert!(read.ends_with("[0];"), "{read}: {}", p.wgsl);
}

#[test]
fn a_geometry_shader_input_array_holds_every_vertex_of_the_primitive() {
    // The CTS transform_feedback.simple.query shader of a line list with adjacency declares two elements for the four vertices.
    let (_, vw, gw, attribs, vm, gm) = geometry("tri.vert", "xfb_lines_adjacency.geom");
    let spec = HashMap::new();
    let input = GeometryInput {
        vs: StageRef { words: &vw, entry: "main", spec: &spec, robust: Default::default() },
        gs: StageRef { words: &gw, entry: "main", spec: &spec, robust: Default::default() },
        vs_map: &vm,
        gs_map: &gm,
        attribs: &attribs,
        slots: attribs.len() as u32,
        extra_group: 1,
    };
    let p = geometry_pass(&input, GeometryDraw::LinesAdjacency, true).unwrap();
    let decl = p.wgsl.lines().find(|l| l.starts_with("var<private> in0_")).unwrap_or_else(|| panic!("{}", p.wgsl));
    assert!(decl.ends_with(": array<vec4<f32>, 4>;"), "{decl}");
    // (The pass writes vertices 0 to 3 of the primitive into it.)
    assert!(p.wgsl.lines().any(|l| l.trim_start().starts_with("in0_") && l.contains("[3] = ")), "{}", p.wgsl);
}

#[test]
fn the_outputs_the_fragment_shader_does_not_read_are_no_varyings_of_the_draw() {
    // The CTS transform_feedback.fuzz geometry shaders write dozens of locations that nothing reads, some of them integers without
    // a Flat decoration, and WebGPU limits a vertex stage's varyings (one fewer for points).
    let (_, _, gw, _, _, mut gm) = geometry("tri.vert", "xfb_int_outputs.geom");
    let spec = HashMap::new();
    let draw = |map: &vk_shader::BindingMap| {
        let input = PulledInput { stage: Stage::Geometry, vs: StageRef { words: &gw, entry: "main", spec: &spec, robust: Default::default() }, map, extra_group: 1 };
        vk_shader::pulled_module(&input, &records_config()).unwrap().wgsl
    };
    let out_of = |w: &str| w.split("struct _wVSOut {").nth(1).and_then(|s| s.split('}').next()).unwrap_or("").to_string();
    let w = draw(&gm);
    assert!(!out_of(&w).contains("@location("), "{w}");
    // The records still carry them all (21 words of header, the 8 of the outputs, the 4 the geometry pass adds): which ones the
    // fragment shader reads moves nothing in them.
    assert!(w.contains("* 33u"), "{w}");
    gm.output_interpolation = vec![(2, " @interpolate(flat)".to_string())];
    let w = draw(&gm);
    let out = out_of(&w);
    assert_eq!(out.matches("@location(").count(), 1, "{w}");
    assert!(out.contains("@location(2) @interpolate(flat) o2: vec3<u32>,"), "{w}");
}
