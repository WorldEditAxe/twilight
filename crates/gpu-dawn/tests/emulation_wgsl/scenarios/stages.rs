//! Compute, geometry and tessellation stages (GS / tess run as compute passes): constant expressions written to
//! SSBOs and transform feedback (the KHR-GL46.constant_expressions cluster), every GS input / output primitive,
//! instancing, streams, every tessellation mode, with and without transform feedback.

use gl_api::imp::*;
use gl_core::enums::*;
use gl_core::types::GLenum;

use crate::harness::*;
use super::gs_tess::{gs_run, tess_run};

pub fn scenarios() -> Vec<Scenario> {
    let mut v = vec![
        sc!("stages/compute_constexpr_ssbo", Api::Core, [], |s| compute_constexpr(s)),
        sc!("stages/compute_constexpr_mixed_types", Api::Core, [], |s| compute_constexpr_types(s)),
        sc!("stages/gs_constexpr_ssbo", Api::Core, [], |s| gs_constexpr(s, false)),
        sc!("stages/gs_constexpr_xfb", Api::Core, [], |s| gs_constexpr(s, true)),
        sc!("stages/tess_constexpr_ssbo", Api::Core, [], |s| tess_constexpr(s, false)),
        sc!("stages/tess_constexpr_xfb", Api::Core, [], |s| tess_constexpr(s, true)),
        sc!("stages/gs_streams_xfb", Api::Core, [], |s| gs_streams(s)),
        sc!("stages/gs_instanced", Api::Core, [], |s| gs_run(s, GL_TRIANGLES, "triangles", "triangle_strip", 6, 2, false)),
        sc!("stages/gs_xfb_triangles", Api::Core, [], |s| gs_run(s, GL_TRIANGLES, "triangles", "triangle_strip", 6, 1, true)),
    ];
    // Geometry shaders: every draw mode with its input primitive, every output primitive.
    let modes: [(&'static str, GLenum, &'static str, i32); 11] = [
        ("points", GL_POINTS, "points", 3),
        ("lines", GL_LINES, "lines", 4),
        ("line_strip", GL_LINE_STRIP, "lines", 4),
        ("line_loop", GL_LINE_LOOP, "lines", 4),
        ("triangles", GL_TRIANGLES, "triangles", 6),
        ("triangle_strip", GL_TRIANGLE_STRIP, "triangles", 5),
        ("triangle_fan", GL_TRIANGLE_FAN, "triangles", 5),
        ("lines_adjacency", GL_LINES_ADJACENCY, "lines_adjacency", 8),
        ("line_strip_adjacency", GL_LINE_STRIP_ADJACENCY, "lines_adjacency", 6),
        ("triangles_adjacency", GL_TRIANGLES_ADJACENCY, "triangles_adjacency", 12),
        ("triangle_strip_adjacency", GL_TRIANGLE_STRIP_ADJACENCY, "triangles_adjacency", 10),
    ];
    for (name, mode, input, count) in modes {
        for out in ["points", "line_strip", "triangle_strip"] {
            v.push(scn(format!("stages/gs/{name}/{out}"), Api::Core, &["@compute"], move |s| gs_run(s, mode, input, out, 6, 1, false)));
        }
    }
    // Tessellation: every domain, spacing, winding and point mode.
    for (dom, pv) in [("triangles", 3), ("quads", 4), ("isolines", 2)] {
        for spacing in ["equal_spacing", "fractional_even_spacing", "fractional_odd_spacing"] {
            for (wind, point) in [("ccw", false), ("cw", false), ("ccw", true)] {
                let name = format!("stages/tess/{dom}/{spacing}/{wind}{}", if point { "/point_mode" } else { "" });
                v.push(scn(name, Api::Core, &["@compute"], move |s| tess_run(s, dom, pv, spacing, wind, point, false, false)));
            }
        }
    }
    for dom in ["triangles", "quads", "isolines"] {
        let pv = match dom {
            "triangles" => 3,
            "quads" => 4,
            _ => 2,
        };
        v.push(scn(format!("stages/tess_xfb/{dom}"), Api::Core, &["@compute"], move |s| tess_run(s, dom, pv, "equal_spacing", "ccw", true, true, false)));
        v.push(scn(format!("stages/tess_gs/{dom}"), Api::Core, &["@compute"], move |s| tess_run(s, dom, pv, "equal_spacing", "ccw", false, false, true)));
    }
    v
}

const SSBO_F: &str = "layout(std430, binding = 0) buffer B { float v[]; } b;\n";

fn setup_pass(s: &mut Sc) {
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
}

fn compute_constexpr(s: &mut Sc) {
    s.step("compute shader with constant expressions");
    let src = "#version 450\nlayout(local_size_x = 4) in;\nlayout(std430, binding = 0) buffer B { float v[]; } b;\n\
const float x = sin(0.5);\nconst int i = int(x * 10.0) + 2;\nconst float p = pow(2.0, 3.0);\nconst vec3 c = normalize(vec3(1.0, 2.0, 2.0));\n\
void main() { uint g = gl_LocalInvocationIndex; if (g == 0u) { b.v[0] = x; b.v[1] = float(i); b.v[2] = p; b.v[3] = c.y; } }\n";
    let p = s.program(&[(GL_COMPUTE_SHADER, src)]);
    glUseProgram(&mut s.c, p);
    let buf = s.buffer_empty(GL_SHADER_STORAGE_BUFFER, 64);
    glBindBufferBase(&mut s.c, GL_SHADER_STORAGE_BUFFER, 0, buf);
    s.step("dispatch");
    glDispatchCompute(&mut s.c, 1, 1, 1);
    glMemoryBarrier(&mut s.c, GL_SHADER_STORAGE_BARRIER_BIT);
    let got = s.read_f32(GL_SHADER_STORAGE_BUFFER, buf, 4);
    s.expect_f32("compute constants", &got, &[0.479_425_5, 6.0, 8.0, 0.666_666_7]);
}

fn compute_constexpr_types(s: &mut Sc) {
    s.step("compute shader with integer / bool / struct constants");
    let src = "#version 450\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer B { uint v[]; } b;\n\
const int a = 7 / 2;\nconst uint u = 0xffffffffu >> 28;\nconst bool t = (3 > 2) && !(1 == 2);\nconst ivec2 iv = ivec2(3, 4) * 2;\n\
const float f = float(a) + floor(2.7);\nconst uint bits = floatBitsToUint(1.0);\nconst int packed = int(packHalf2x16(vec2(1.0, 2.0)) & 0xffu);\n\
void main() { b.v[0] = uint(a); b.v[1] = u; b.v[2] = t ? 1u : 0u; b.v[3] = uint(iv.y); b.v[4] = uint(f); b.v[5] = bits; b.v[6] = uint(packed); }\n";
    let p = s.program(&[(GL_COMPUTE_SHADER, src)]);
    glUseProgram(&mut s.c, p);
    let buf = s.buffer_empty(GL_SHADER_STORAGE_BUFFER, 64);
    glBindBufferBase(&mut s.c, GL_SHADER_STORAGE_BUFFER, 0, buf);
    s.step("dispatch");
    glDispatchCompute(&mut s.c, 1, 1, 1);
    glMemoryBarrier(&mut s.c, GL_SHADER_STORAGE_BARRIER_BIT);
    let got = s.read_words(GL_SHADER_STORAGE_BUFFER, buf, 7);
    if got[..6] != [3, 15, 1, 8, 5, 0x3f80_0000] {
        s.problem(format!("compute integer constants: {got:?}"));
    }
}

const GS_FS: &str = "#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(1.0); }\n";

fn gs_constexpr(s: &mut Sc, xfb: bool) {
    s.step("geometry shader with constant expressions");
    let gs = format!(
        "#version 450\nlayout(points) in;\nlayout(points, max_vertices = 1) out;\n{SSBO_F}out float r;\nconst float x = sin(0.5);\nconst float y = sqrt(16.0) + 1.0;\n\
void main() {{ b.v[0] = x; b.v[1] = y; r = x; gl_Position = gl_in[0].gl_Position; EmitVertex(); EndPrimitive(); }}\n"
    );
    let stages = [(GL_VERTEX_SHADER, VS_POS), (GL_GEOMETRY_SHADER, gs.as_str()), (GL_FRAGMENT_SHADER, GS_FS)];
    let p = if xfb { s.xfb_program(&stages, &["r"], GL_INTERLEAVED_ATTRIBS) } else { s.program(&stages) };
    glUseProgram(&mut s.c, p);
    setup_pass(s);
    let buf = s.buffer_empty(GL_SHADER_STORAGE_BUFFER, 64);
    glBindBufferBase(&mut s.c, GL_SHADER_STORAGE_BUFFER, 0, buf);
    let xb = s.buffer_empty(GL_TRANSFORM_FEEDBACK_BUFFER, 64);
    if xfb {
        glBindBufferBase(&mut s.c, GL_TRANSFORM_FEEDBACK_BUFFER, 0, xb);
        glBeginTransformFeedback(&mut s.c, GL_POINTS);
    }
    s.step("draw");
    glDrawArrays(&mut s.c, GL_POINTS, 0, 1);
    if xfb {
        glEndTransformFeedback(&mut s.c);
    }
    glMemoryBarrier(&mut s.c, GL_ALL_BARRIER_BITS);
    let got = s.read_f32(GL_SHADER_STORAGE_BUFFER, buf, 2);
    s.expect_f32("gs ssbo constants", &got, &[0.479_425_5, 5.0]);
    if xfb {
        let got = s.read_f32(GL_TRANSFORM_FEEDBACK_BUFFER, xb, 1);
        s.expect_f32("gs xfb constant", &got, &[0.479_425_5]);
    }
}

const TESS_VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nvoid main() { gl_Position = pos; }\n";

fn tcs(vertices: u32, extra: &str, store: bool) -> String {
    format!(
        "#version 450\nlayout(vertices = {vertices}) out;\n{SSBO_F}{extra}const float x = sin(0.5);\nvoid main() {{\n  if (gl_InvocationID == 0) {{\n    {}\n    gl_TessLevelOuter[0] = 2.0; gl_TessLevelOuter[1] = 2.0; gl_TessLevelOuter[2] = 2.0; gl_TessLevelOuter[3] = 2.0;\n    gl_TessLevelInner[0] = 2.0; gl_TessLevelInner[1] = 2.0;\n  }}\n  gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n}}\n",
        if store { "b.v[0] = x;" } else { "" }
    )
}

fn tes(layout: &str, pos: &str, extra: &str, store: bool) -> String {
    format!(
        "#version 450\nlayout({layout}) in;\n{SSBO_F}{extra}const float x = sin(0.5);\nvoid main() {{\n  {}\n  gl_Position = {pos};\n}}\n",
        if store { "b.v[1] = x + 1.0; r = x;" } else { "" }
    )
}

fn tess_constexpr(s: &mut Sc, xfb: bool) {
    s.step("tessellation shaders with constant expressions");
    let c = tcs(3, "", true);
    let e = tes(
        "triangles, equal_spacing, point_mode",
        "gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position + gl_TessCoord.z * gl_in[2].gl_Position",
        "out float r;\n",
        true,
    );
    let stages = [(GL_VERTEX_SHADER, TESS_VS), (GL_TESS_CONTROL_SHADER, c.as_str()), (GL_TESS_EVALUATION_SHADER, e.as_str()), (GL_FRAGMENT_SHADER, GS_FS)];
    let p = if xfb { s.xfb_program(&stages, &["r"], GL_INTERLEAVED_ATTRIBS) } else { s.program(&stages) };
    glUseProgram(&mut s.c, p);
    setup_pass(s);
    glPatchParameteri(&mut s.c, GL_PATCH_VERTICES, 3);
    let buf = s.buffer_empty(GL_SHADER_STORAGE_BUFFER, 64);
    glBindBufferBase(&mut s.c, GL_SHADER_STORAGE_BUFFER, 0, buf);
    let xb = s.buffer_empty(GL_TRANSFORM_FEEDBACK_BUFFER, 256);
    if xfb {
        glBindBufferBase(&mut s.c, GL_TRANSFORM_FEEDBACK_BUFFER, 0, xb);
        glBeginTransformFeedback(&mut s.c, GL_POINTS);
    }
    s.step("draw patches");
    glDrawArrays(&mut s.c, GL_PATCHES, 0, 3);
    if xfb {
        glEndTransformFeedback(&mut s.c);
    }
    glMemoryBarrier(&mut s.c, GL_ALL_BARRIER_BITS);
    let got = s.read_f32(GL_SHADER_STORAGE_BUFFER, buf, 2);
    s.expect_f32("tess ssbo constants", &got, &[0.479_425_5, 1.479_425_5]);
    if xfb {
        let got = s.read_f32(GL_TRANSFORM_FEEDBACK_BUFFER, xb, 1);
        s.expect_f32("tess xfb constant", &got, &[0.479_425_5]);
    }
}

fn gs_streams(s: &mut Sc) {
    s.step("geometry shader with two streams");
    let gs = "#version 450\nlayout(points) in;\nlayout(points, max_vertices = 2) out;\n\
layout(stream = 0, xfb_buffer = 0, xfb_offset = 0) out float a;\nlayout(stream = 1, xfb_buffer = 1, xfb_offset = 0) out float bb;\n\
void main() { a = 1.0; bb = 2.0; gl_Position = gl_in[0].gl_Position; EmitStreamVertex(0); EndStreamPrimitive(0); EmitStreamVertex(1); EndStreamPrimitive(1); }\n";
    let stages = [(GL_VERTEX_SHADER, VS_POS), (GL_GEOMETRY_SHADER, gs), (GL_FRAGMENT_SHADER, GS_FS)];
    let p = s.program(&stages);
    glUseProgram(&mut s.c, p);
    setup_pass(s);
    let b0 = s.buffer_empty(GL_TRANSFORM_FEEDBACK_BUFFER, 64);
    glBindBufferBase(&mut s.c, GL_TRANSFORM_FEEDBACK_BUFFER, 0, b0);
    let b1 = s.buffer_empty(GL_TRANSFORM_FEEDBACK_BUFFER, 64);
    glBindBufferBase(&mut s.c, GL_TRANSFORM_FEEDBACK_BUFFER, 1, b1);
    glBeginTransformFeedback(&mut s.c, GL_POINTS);
    s.step("draw");
    glDrawArrays(&mut s.c, GL_POINTS, 0, 1);
    glEndTransformFeedback(&mut s.c);
    let g0 = s.read_f32(GL_TRANSFORM_FEEDBACK_BUFFER, b0, 1);
    let g1 = s.read_f32(GL_TRANSFORM_FEEDBACK_BUFFER, b1, 1);
    s.expect_f32("stream 0", &g0, &[1.0]);
    s.expect_f32("stream 1", &g1, &[2.0]);
}

