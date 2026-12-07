//! Parameterized geometry / tessellation scenarios.

use gl_api::imp::*;
use gl_core::enums::*;
use gl_core::types::GLenum;

use crate::harness::*;

fn draw_count(mode: GLenum) -> i32 {
    match mode {
        GL_POINTS => 3,
        GL_LINES | GL_LINE_STRIP | GL_LINE_LOOP | GL_LINES_ADJACENCY => 4,
        GL_TRIANGLES => 6,
        GL_TRIANGLE_STRIP | GL_TRIANGLE_FAN => 5,
        GL_LINE_STRIP_ADJACENCY => 6,
        GL_TRIANGLES_ADJACENCY => 12,
        _ => 10,
    }
}

/// A geometry shader taking `input` primitives and emitting `out` (all vertices of the input), drawn with `mode`.
pub fn gs_run(s: &mut Sc, mode: GLenum, input: &str, out: &str, max_v: i32, invocations: i32, xfb: bool) {
    s.step("geometry shader");
    let inv = if invocations > 1 { format!(", invocations = {invocations}") } else { String::new() };
    let gs = format!(
        "#version 450\nlayout({input}{inv}) in;\nlayout({out}, max_vertices = {max_v}) out;\nin vec4 vv[];\nout vec4 gv;\n\
void main() {{ for (int i = 0; i < gl_in.length(); i++) {{ gl_Position = gl_in[i].gl_Position; gv = vv[i] + vec4(float(gl_PrimitiveIDIn)); EmitVertex(); }} EndPrimitive(); }}\n"
    );
    let vs = "#version 450\nlayout(location = 0) in vec4 pos;\nout vec4 vv;\nvoid main() { vv = pos; gl_Position = pos; }\n";
    let fs = "#version 450\nin vec4 gv;\nlayout(location = 0) out vec4 c;\nvoid main() { c = gv; }\n";
    let stages = [(GL_VERTEX_SHADER, vs), (GL_GEOMETRY_SHADER, gs.as_str()), (GL_FRAGMENT_SHADER, fs)];
    let p = if xfb { s.xfb_program(&stages, &["gv"], GL_INTERLEAVED_ATTRIBS) } else { s.program(&stages) };
    glUseProgram(&mut s.c, p);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    let xb = s.buffer_empty(GL_TRANSFORM_FEEDBACK_BUFFER, 4096);
    if xfb {
        glBindBufferBase(&mut s.c, GL_TRANSFORM_FEEDBACK_BUFFER, 0, xb);
        let prim = match out {
            "points" => GL_POINTS,
            "line_strip" => GL_LINES,
            _ => GL_TRIANGLES,
        };
        glBeginTransformFeedback(&mut s.c, prim);
    }
    s.step("draw");
    glDrawArrays(&mut s.c, mode, 0, draw_count(mode));
    if xfb {
        glEndTransformFeedback(&mut s.c);
    }
}

/// Tessellation of two patches of `dom`, optionally captured (point mode) or followed by a geometry shader.
#[allow(clippy::too_many_arguments)]
pub fn tess_run(s: &mut Sc, dom: &str, pv: i32, spacing: &str, wind: &str, point: bool, xfb: bool, with_gs: bool) {
    s.step("tessellation");
    let tcs = format!(
        "#version 450\nlayout(vertices = {pv}) out;\nvoid main() {{\n  gl_TessLevelOuter[0] = 3.0; gl_TessLevelOuter[1] = 3.0; gl_TessLevelOuter[2] = 3.0; gl_TessLevelOuter[3] = 3.0;\n  gl_TessLevelInner[0] = 3.0; gl_TessLevelInner[1] = 3.0;\n  gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n}}\n"
    );
    let pos = match dom {
        "triangles" => "gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position + gl_TessCoord.z * gl_in[2].gl_Position",
        "quads" => "mix(mix(gl_in[0].gl_Position, gl_in[1].gl_Position, gl_TessCoord.x), mix(gl_in[3].gl_Position, gl_in[2].gl_Position, gl_TessCoord.x), gl_TessCoord.y)",
        _ => "mix(gl_in[0].gl_Position, gl_in[1].gl_Position, gl_TessCoord.x + gl_TessCoord.y * 0.1)",
    };
    let pm = if point { ", point_mode" } else { "" };
    let r_decl = if xfb { "out float r;\n" } else { "" };
    let r_set = if xfb { "r = gl_TessCoord.x;" } else { "" };
    let tes = format!("#version 450\nlayout({dom}, {spacing}, {wind}{pm}) in;\n{r_decl}void main() {{ {r_set} gl_Position = {pos}; }}\n");
    let fs = "#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(1.0); }\n";
    let gs_in = if point {
        "points"
    } else if dom == "isolines" {
        "lines"
    } else {
        "triangles"
    };
    let gs_out = if point {
        "points"
    } else if dom == "isolines" {
        "line_strip"
    } else {
        "triangle_strip"
    };
    let gs = format!(
        "#version 450\nlayout({gs_in}) in;\nlayout({gs_out}, max_vertices = 3) out;\nvoid main() {{ for (int i = 0; i < gl_in.length(); i++) {{ gl_Position = gl_in[i].gl_Position; EmitVertex(); }} EndPrimitive(); }}\n"
    );
    let mut stages: Vec<(GLenum, &str)> = vec![(GL_VERTEX_SHADER, "#version 450\nlayout(location = 0) in vec4 pos;\nvoid main() { gl_Position = pos; }\n"), (GL_TESS_CONTROL_SHADER, tcs.as_str()), (GL_TESS_EVALUATION_SHADER, tes.as_str())];
    if with_gs {
        stages.push((GL_GEOMETRY_SHADER, gs.as_str()));
    }
    stages.push((GL_FRAGMENT_SHADER, fs));
    let p = if xfb { s.xfb_program(&stages, &["r"], GL_INTERLEAVED_ATTRIBS) } else { s.program(&stages) };
    glUseProgram(&mut s.c, p);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    glPatchParameteri(&mut s.c, GL_PATCH_VERTICES, pv);
    let xb = s.buffer_empty(GL_TRANSFORM_FEEDBACK_BUFFER, 8192);
    if xfb {
        glBindBufferBase(&mut s.c, GL_TRANSFORM_FEEDBACK_BUFFER, 0, xb);
        glBeginTransformFeedback(&mut s.c, GL_POINTS);
    }
    s.step("draw patches");
    glDrawArrays(&mut s.c, GL_PATCHES, 0, pv * 2);
    if xfb {
        glEndTransformFeedback(&mut s.c);
    }
}
