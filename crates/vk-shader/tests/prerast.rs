//! The pre-rasterization passes `tess_modules` generates for the glslang-built tessellation fixtures.

mod common;

use vk_shader::{IndexKind, TessPrim};

use common::modules;

#[test]
fn the_three_passes_of_a_triangle_patch() {
    let m = modules("tri.vert", "tri.tesc", "tri.tese");
    assert_eq!(m.layout.prim, TessPrim::Triangles);
    assert_eq!(m.layout.cp_count, 3);
    // The vertex cache: position, point size, then the color the control shader reads.
    assert_eq!(m.layout.cache_stride, 5 + 4);
    // A control point: the same, plus the clip and cull distance arrays of the control shader's gl_PerVertex block.
    assert_eq!(m.layout.cp_stride, 5 + 8 + 8 + 4);
    // A patch: the six levels, then the per-patch output.
    assert_eq!(m.layout.patch_stride, 6 + 4);
    for k in IndexKind::ALL {
        let c = m.cache_for(k);
        assert!(c.wgsl.contains("fn vk_main("), "{k:?}");
        assert!(c.wgsl.contains("@compute"), "{k:?}");
        assert!(!c.wgsl.contains("_u._w_"), "{k:?}");
    }
    assert!(m.cache_for(IndexKind::U16).wgsl.contains("_wib"));
    assert!(!m.cache_for(IndexKind::None).wgsl.contains("_wib"));
    assert!(m.control.wgsl.contains("@compute @workgroup_size(3)"), "{}", m.control.wgsl);
    assert!(m.control.wgsl.contains("vk_state.pc.inner"), "{}", m.control.wgsl);
    assert!(m.eval.wgsl.contains("@vertex"), "{}", m.eval.wgsl);
    assert!(m.eval.wgsl.contains("vk_state.y_flip"), "{}", m.eval.wgsl);
    assert!(!m.eval.wgsl.contains("_u._w_"));
}

#[test]
fn quads_isolines_and_points() {
    let m = modules("quad.vert", "quad.tesc", "quad.tese");
    assert_eq!((m.layout.prim, m.layout.cp_count, m.layout.verts_per_prim), (TessPrim::Triangles, 4, 3));
    // The evaluation shader samples a texture and the control shader reads a uniform buffer.
    assert!(m.eval.wgsl.contains("textureSampleLevel"), "{}", m.eval.wgsl);
    let i = modules("quad.vert", "quad.tesc", "iso.tese");
    assert_eq!((i.layout.prim, i.layout.verts_per_prim), (TessPrim::Lines, 2));
    let p = modules("tri.vert", "tri.tesc", "points.tese");
    assert_eq!((p.layout.prim, p.layout.verts_per_prim), (TessPrim::Points, 1));
}

#[test]
fn modes_declared_by_the_control_shader_alone() {
    // glslang's HLSL front end declares quads, the spacing and the vertex order on the hull shader and nothing on the domain
    // shader: the domain is still quads (two triangles per cell), and the clockwise order swaps the last two vertices.
    let m = modules("quad.vert", "hull.tesc", "domain.tese");
    assert_eq!((m.layout.prim, m.layout.cp_count, m.layout.verts_per_prim), (TessPrim::Triangles, 1, 3));
    assert!(m.control.wgsl.contains("@compute"), "{}", m.control.wgsl);
    assert!(m.eval.wgsl.contains("@vertex"), "{}", m.eval.wgsl);
    // The quad tessellator is the one in the generated module (a triangle domain has a different one).
    assert!(m.eval.wgsl.contains("_w_fx(oc.w)"), "{}", m.eval.wgsl);
    let tri = modules("tri.vert", "tri.tesc", "tri.tese");
    assert!(!tri.eval.wgsl.contains("_w_fx(oc.w)"));
}

#[test]
fn an_array_of_per_patch_blocks_is_stored_by_element() {
    // `patch out Block { .. } b[2]`: the elements are patch data, not an array over the control points.
    let m = modules("tri.vert", "patchblock.tesc", "patchblock.tese");
    assert!(!m.control.wgsl.contains("$k"), "{}", m.control.wgsl);
    assert!(!m.eval.wgsl.contains("$k"), "{}", m.eval.wgsl);
    // The six levels, then two blocks of four values.
    assert_eq!(m.layout.patch_stride, 6 + 8);
}

#[test]
fn tessellation_levels_a_control_shader_starts_with_are_stored_by_one_invocation_before_it_runs() {
    let m = modules("tri.vert", "tess_level_initializer.tesc", "tri.tese");
    let w = &m.control.wgsl;
    let i = w.find("fn main_").and_then(|i| w[i..].find("if (gl_InvocationID == 0i) {").map(|j| i + j)).unwrap_or_else(|| panic!("{w}"));
    assert!(
        w[i..].starts_with(
            "if (gl_InvocationID == 0i) {\n    gl_TessLevelInner = c26;\n  }\n  workgroupBarrier();\n  if (gl_InvocationID == 0i) {\n    gl_TessLevelOuter = c27;\n  }\n  workgroupBarrier();"
        ),
        "{}",
        &w[i..]
    );
    assert!(w.contains("const c26: array<f32, 2> = array<f32, 2>(1.0f, 1.0f);") && w.contains("const c27: array<f32, 4> = array<f32, 4>(1.0f, 1.0f, 1.0f, 1.0f);"), "{w}");
    assert!(w.contains("var<private> gl_InvocationID: i32;") && w.contains("gl_InvocationID = i32(li);"), "{w}");
}
