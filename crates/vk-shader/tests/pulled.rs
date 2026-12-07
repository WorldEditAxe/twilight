//! The pulled vertex stage `pulled_module` generates for the glslang-built vertex fixtures.

mod common;

use vk_shader::{ExtraType, IndexKind, PullAttribData, PullParams, PullPolygon, PullPrim, PulledFace, PulledTopology};

use common::{pulled, pulled_config, pulled_conservative, pulled_robust, wgsl_conservative};

#[test]
fn polygon_mode_line_draws_the_edges_of_every_triangle() {
    let cfg = pulled_config("tri.vert", PullPrim::Triangles, PullPolygon::Line, IndexKind::None);
    // Three edges of two vertices each, per triangle.
    assert_eq!(cfg.topology(), PulledTopology::Lines);
    assert_eq!(cfg.vertex_count(3), 6);
    assert_eq!(cfg.vertex_count(6), 12);
    assert_eq!(cfg.vertex_count(2), 0);
    let m = pulled("tri.vert", &cfg);
    assert!(m.wgsl.contains("@vertex"), "{}", m.wgsl);
    assert!(m.wgsl.contains("fn vk_main("), "{}", m.wgsl);
    // The Y flip and the viewport transform of the state buffer are applied to the position.
    assert!(m.wgsl.contains("vk_state.y_flip"), "{}", m.wgsl);
    assert!(!m.wgsl.contains("_u._w_"), "{}", m.wgsl);
    assert!(!m.wgsl.contains("_wib"), "{}", m.wgsl);
}

#[test]
fn polygon_mode_point_draws_each_vertex_once() {
    let cfg = pulled_config("tri.vert", PullPrim::Triangles, PullPolygon::Point, IndexKind::None);
    assert_eq!(cfg.topology(), PulledTopology::Points);
    assert_eq!(cfg.vertex_count(7), 7);
    // With a facing test the corners of the triangles that are kept are drawn.
    let mut culled = cfg.clone();
    culled.face = Some(PulledFace { front: true, back: false, ccw: true });
    assert_eq!(culled.vertex_count(6), 6);
    assert!(pulled("tri.vert", &culled).wgsl.contains("_w_keepface"));
}

#[test]
fn fans_and_strips_have_their_own_triangle_counts() {
    let fan = pulled_config("tri.vert", PullPrim::TriangleFan, PullPolygon::Line, IndexKind::None);
    assert_eq!(fan.vertex_count(5), 3 * 3 * 2);
    let strip = pulled_config("tri.vert", PullPrim::TriangleStrip, PullPolygon::Line, IndexKind::U16);
    assert_eq!(strip.vertex_count(4), 2 * 3 * 2);
    assert!(pulled("tri.vert", &strip).wgsl.contains("_wib"));
}

#[test]
fn the_extra_group_has_the_pull_parameters_the_slots_and_the_indices() {
    let cfg = pulled_config("quad.vert", PullPrim::Triangles, PullPolygon::Line, IndexKind::U32);
    let m = pulled("quad.vert", &cfg);
    let bindings: Vec<_> = m.extras.iter().map(|e| (e.binding, e.ty)).collect();
    // (The parameters are a read-only storage buffer: the pass has no uniform buffer to spare.)
    let mut want = vec![(0, ExtraType::ReadOnlyStorage)];
    want.extend((0..cfg.slots).map(|i| (2 + i, ExtraType::ReadOnlyStorage)));
    want.push((2 + cfg.slots, ExtraType::ReadOnlyStorage));
    assert_eq!(bindings, want);
}

#[test]
fn flat_attributes_come_from_the_provoking_vertex() {
    let mut cfg = pulled_config("tri.vert", PullPrim::Triangles, PullPolygon::Fill, IndexKind::None);
    cfg.provoking_last = true;
    assert!(pulled("tri.vert", &cfg).wgsl.contains("@vertex"));
}

#[test]
fn large_points_are_quads_of_the_size_the_stage_writes() {
    let mut cfg = pulled_config("psize_attr.vert", PullPrim::Points, PullPolygon::Fill, IndexKind::None);
    assert_eq!(cfg.topology(), PulledTopology::Points);
    cfg.large_points = true;
    // Six vertices (two triangles) per point.
    assert_eq!(cfg.topology(), PulledTopology::Triangles);
    assert_eq!(cfg.vertex_count(4), 24);
    let m = pulled("psize_attr.vert", &cfg);
    // The size is the stage's gl_PointSize, measured against the viewport the state buffer describes.
    assert!(m.wgsl.contains("select(1.0f, v.psize, true)"), "{}", m.wgsl);
    assert!(m.wgsl.contains("vk_state.vp_size"), "{}", m.wgsl);
    assert!(!m.wgsl.contains("_u._w_"), "{}", m.wgsl);
    // The point coordinate grows downwards in the image (its origin is the upper left); the epilogue flips the y of the position
    // after the corners of the square are added, so the corner it counts from the bottom is the top one.
    assert!(m.wgsl.contains("select((1.0f - cy) * 0.5f, (cy + 1.0f) * 0.5f, true)"), "{}", m.wgsl);
}

#[test]
fn a_stage_that_writes_no_point_size_draws_points_of_one() {
    let mut cfg = pulled_config("tri.vert", PullPrim::Triangles, PullPolygon::Point, IndexKind::None);
    cfg.large_points = true;
    let m = pulled("tri.vert", &cfg);
    assert!(m.wgsl.contains("select(1.0f, v.psize, false)"), "{}", m.wgsl);
}

#[test]
fn wide_lines_are_quads_of_the_line_width() {
    let mut cfg = pulled_config("tri.vert", PullPrim::Lines, PullPolygon::Fill, IndexKind::None);
    assert_eq!(cfg.topology(), PulledTopology::Lines);
    cfg.wide_lines = true;
    assert_eq!(cfg.topology(), PulledTopology::Triangles);
    assert_eq!(cfg.vertex_count(4), 12);
    let m = pulled("tri.vert", &cfg);
    assert!(m.wgsl.contains("vk_state.line_width"), "{}", m.wgsl);
    assert!(!m.wgsl.contains("_u._w_"), "{}", m.wgsl);
}

#[test]
fn the_analysis_tells_a_constant_point_size_from_a_written_one() {
    use common::{stage_of, words};
    let one = vk_shader::analyze(&words("psize_one.vert"), "main", stage_of("psize_one.vert")).unwrap();
    assert!(one.builtins_out.iter().any(|b| b == "gl_PointSize"));
    assert!(one.point_size_one);
    let attr = vk_shader::analyze(&words("psize_attr.vert"), "main", stage_of("psize_attr.vert")).unwrap();
    assert!(!attr.point_size_one);
}

#[test]
fn robust_vertex_reads_stop_at_the_end_of_the_buffer() {
    let cfg = pulled_config("quad.vert", PullPrim::Triangles, PullPolygon::Fill, IndexKind::None);
    let plain = pulled("quad.vert", &cfg);
    assert!(!plain.wgsl.contains("_w_rdr"), "{}", plain.wgsl);
    let m = pulled_robust("quad.vert", &cfg);
    // Each attribute reads through the limit its record carries; bytes past it are zero. An attribute with a byte past the
    // limit has the limit of zero bytes (it is out of bounds as a whole).
    assert!(m.wgsl.contains("fn _w_rdr0(a: u32, lim: u32) -> u32"), "{}", m.wgsl);
    assert!(m.wgsl.contains("_w_rdr0(") && m.wgsl.contains(", _wl0)"), "{}", m.wgsl);
    assert!(m.wgsl.contains("let _wl0 = select(0u, _wa0.pad, "), "{}", m.wgsl);
    assert!(m.wgsl.contains("if (base >= lim || w >= arrayLength(&_wvb0)) { return 0u; }"), "{}", m.wgsl);
    assert!(m.wgsl.contains("return v & ((1u << ((lim - base) * 8u)) - 1u);"), "{}", m.wgsl);
}

#[test]
fn blue_first_and_srgb_attributes_are_decoded_by_the_stage() {
    use vk_shader::gl::{GL_BGR, GL_BGRA, GL_UNSIGNED_BYTE, PULL_SRGB8};
    let mut cfg = pulled_config("quad.vert", PullPrim::Triangles, PullPolygon::Fill, IndexKind::None);
    let plain = pulled("quad.vert", &cfg);
    assert!(!plain.wgsl.contains("_w_srgb(("), "{}", plain.wgsl);
    // The position as three bytes stored blue first, the coordinates as sRGB bytes (the alpha stays as it is).
    cfg.attribs[0].format = vk_shader::AttribFormat { gl_type: GL_UNSIGNED_BYTE, size: GL_BGR, normalized: true, integer: false };
    cfg.attribs[1].format = vk_shader::AttribFormat { gl_type: PULL_SRGB8, size: GL_BGRA, normalized: true, integer: false };
    let m = pulled("quad.vert", &cfg);
    assert!(m.wgsl.contains("fn _w_srgb(x: f32) -> f32"), "{}", m.wgsl);
    assert!(m.wgsl.contains("_w_srgb((f32("), "{}", m.wgsl);
    assert!(m.wgsl.contains("+ 2u)) & 0xffu)) / 255.0f), (f32((_w_rd0("), "{}", m.wgsl);
    assert!(m.wgsl.contains("+ 3u)) & 0xffu) / 255.0f))).xy"), "{}", m.wgsl);
}

#[test]
fn pull_limits_are_written_into_the_attribute_records() {
    let p = PullParams { count: 3, instances: 1, attribs: vec![PullAttribData { location: 1, offset: 16, stride: 8, divisor: 0, limit: 100 }], ..Default::default() };
    let bytes = vk_shader::pull_uniform(&p);
    // The header (parameters and index limit) takes 64 bytes; the records of locations 0 and 1 follow, 48 bytes each.
    let rec = 64 + 48;
    let word = |at: usize| u32::from_le_bytes(bytes[rec + at..rec + at + 4].try_into().unwrap());
    assert_eq!((word(0), word(4), word(8), word(12)), (16, 8, 0, 100));
}

#[test]
fn conservative_primitives_are_enclosed_and_carry_the_offsets_to_their_vertices() {
    let mut triangles = pulled_config("tri.vert", PullPrim::Triangles, PullPolygon::Fill, IndexKind::None);
    triangles.conservative = true;
    let mut lines = pulled_config("tri.vert", PullPrim::Lines, PullPolygon::Fill, IndexKind::None);
    (lines.wide_lines, lines.conservative) = (true, true);
    let mut points = pulled_config("psize_attr.vert", PullPrim::Points, PullPolygon::Fill, IndexKind::None);
    (points.large_points, points.conservative) = (true, true);
    for (vs, cfg) in [("tri.vert", &triangles), ("tri.vert", &lines), ("psize_attr.vert", &points)] {
        let m = pulled_conservative(vs, cfg);
        // The mode and the reach are in the state buffer; the offsets leave through two linear varyings after the others, and
        // the vertices themselves (of a triangle) through two flat ones.
        assert!(m.wgsl.contains("vk_state.cons"), "{cfg:?}: {}", m.wgsl);
        assert!(m.wgsl.contains("@location(6) @interpolate(linear) _wcr0: vec4<f32>"), "{cfg:?}: {}", m.wgsl);
        assert!(m.wgsl.contains("@location(7) @interpolate(linear) _wcr1: vec2<f32>"), "{cfg:?}: {}", m.wgsl);
        assert!(m.wgsl.contains("@location(8) @interpolate(flat) _wca0: vec4<f32>"), "{cfg:?}: {}", m.wgsl);
        assert!(m.wgsl.contains("@location(9) @interpolate(flat) _wca1: vec2<f32>"), "{cfg:?}: {}", m.wgsl);
        assert!(!m.wgsl.contains("_u._w_"), "{cfg:?}: {}", m.wgsl);
    }
    assert!(pulled_conservative("tri.vert", &triangles).wgsl.contains("o._wca0 = vec4<f32>(ws[0], ws[1]);"));
    // A draw that is not conservative writes zeros to the varyings the fragment stage reads.
    let plain = pulled_config("tri.vert", PullPrim::Triangles, PullPolygon::Line, IndexKind::None);
    let m = pulled_conservative("tri.vert", &plain);
    assert!(m.wgsl.contains("_wcr0"), "{}", m.wgsl);
    assert!(!m.wgsl.contains("vk_state.cons"), "{}", m.wgsl);
}

#[test]
fn the_fragment_stage_tests_its_pixel_against_the_primitive() {
    let w = wgsl_conservative("compare.frag");
    assert!(w.contains("@location(6) @interpolate(linear) vk_cr0: vec4<f32>"), "{w}");
    // A triangle's vertices are the whole ones of the vertex stage less the pixel's center, the same in every pass of a draw.
    assert!(w.contains("@location(8) @interpolate(flat) vk_ca0: vec4<f32>"), "{w}");
    assert!(w.contains("vk_in.vk_ca0 - vec4<f32>(vk_ce, vk_ce)") && w.contains("vk_state.cons2.xy"), "{w}");
    assert!(w.contains("vk_cons_test(vk_co0, vk_co1, vk_state.cons.y, vk_state.cons.x > 1.5f)"), "{w}");
    assert!(w.contains("fn vk_cons_tri(") && w.contains("fn vk_cons_rect(") && w.contains("fn vk_cons_square("), "{w}");
    // The built-in `gl_FragFullyCoveredNV` is only computed for the shaders that read it.
    assert!(!w.contains("gl_FragFullyCoveredNV"), "{w}");
}
