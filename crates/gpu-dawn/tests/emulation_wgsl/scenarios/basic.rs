//! Plain draws, primitive restart, the index rewrite (adjacency modes without a geometry shader), indirect draws,
//! multi-draw indirect with a GPU draw count, instancing, queries and pipeline statistics, transform feedback.

use std::ffi::c_void;

use gl_api::imp::*;
use gl_core::enums::*;
use gl_core::types::GLenum;

use crate::harness::*;

pub fn scenarios() -> Vec<Scenario> {
    let mut v = vec![
        sc!("basic/triangles", Api::Core, [], |s| triangles(s)),
        sc!("basic/triangles_es", Api::Es, [], |s| triangles_es(s)),
        sc!("indirect/arrays", Api::Core, [], |s| indirect(s, false, 1, false)),
        sc!("indirect/elements", Api::Core, [], |s| indirect(s, true, 1, false)),
        sc!("indirect/multi_arrays", Api::Core, [], |s| indirect(s, false, 3, false)),
        sc!("indirect/multi_elements", Api::Core, [], |s| indirect(s, true, 3, false)),
        sc!("indirect/count_arrays", Api::Core, [], |s| indirect(s, false, 3, true)),
        sc!("indirect/count_elements", Api::Core, [], |s| indirect(s, true, 3, true)),
        sc!("indirect/gpu_written_command", Api::Core, ["@compute"], |s| gpu_written_command(s)),
        sc!("draw/instanced_base_instance", Api::Core, [], |s| instanced(s)),
        sc!("draw/multi_draw_arrays", Api::Core, [], |s| multi_draw(s)),
        sc!("query/pipeline_statistics", Api::Core, [], |s| pipeline_stats(s)),
        sc!("query/occlusion_and_primitives", Api::Core, [], |s| queries(s)),
        sc!("xfb/interleaved_triangles", Api::Core, [], |s| xfb(s, GL_TRIANGLES, GL_TRIANGLES, true)),
        sc!("xfb/separate_lines", Api::Core, [], |s| xfb(s, GL_LINES, GL_LINES, false)),
        sc!("xfb/points", Api::Core, [], |s| xfb(s, GL_POINTS, GL_POINTS, true)),
        sc!("xfb/strip_to_triangles", Api::Core, [], |s| xfb(s, GL_TRIANGLE_STRIP, GL_TRIANGLES, true)),
        sc!("xfb/draw_transform_feedback", Api::Core, [], |s| xfb_draw(s)),
    ];
    // Primitive restart: CPU resolved and GPU rewritten (indirect) draws, every index type.
    let modes: [(&'static str, GLenum); 7] = [
        ("triangles", GL_TRIANGLES),
        ("triangle_strip", GL_TRIANGLE_STRIP),
        ("triangle_fan", GL_TRIANGLE_FAN),
        ("lines", GL_LINES),
        ("line_strip", GL_LINE_STRIP),
        ("line_loop", GL_LINE_LOOP),
        ("points", GL_POINTS),
    ];
    for (name, mode) in modes {
        for (tn, ty) in [("u8", GL_UNSIGNED_BYTE), ("u16", GL_UNSIGNED_SHORT), ("u32", GL_UNSIGNED_INT)] {
            for fixed in [false, true] {
                v.push(scn(format!("restart/{name}/{tn}/{}", if fixed { "fixed" } else { "custom" }), Api::Core, &[], move |s| restart(s, mode, ty, fixed, false)));
            }
            // Fixed-index restart of strips is WebGPU's own for 16 / 32-bit indices: drawn natively (TS draw.ts); the
            // GPU rewrite is for the other modes and for 8-bit indices.
            let strip = matches!(mode, GL_TRIANGLE_STRIP | GL_LINE_STRIP);
            let markers: &'static [&'static str] = if strip && ty != GL_UNSIGNED_BYTE { &[] } else { &["outIdx"] };
            v.push(scn(format!("restart_indirect/{name}/{tn}"), Api::Core, markers, move |s| restart(s, mode, ty, true, true)));
        }
    }
    // Adjacency primitives without a geometry shader (rewritten to plain primitives), CPU and indirect.
    for (name, mode) in [
        ("lines_adjacency", GL_LINES_ADJACENCY),
        ("line_strip_adjacency", GL_LINE_STRIP_ADJACENCY),
        ("triangles_adjacency", GL_TRIANGLES_ADJACENCY),
        ("triangle_strip_adjacency", GL_TRIANGLE_STRIP_ADJACENCY),
    ] {
        v.push(scn(format!("rewrite/adjacency_no_gs/{name}/arrays"), Api::Core, &[], move |s| adjacency(s, mode, false)));
        v.push(scn(format!("rewrite/adjacency_no_gs/{name}/indirect"), Api::Core, &["outIdx"], move |s| adjacency(s, mode, true)));
    }
    v
}

fn pos_program(s: &mut Sc) -> u32 {
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, FS_RED)]);
    glUseProgram(&mut s.c, p);
    p
}

fn triangles(s: &mut Sc) {
    s.step("program");
    pos_program(s);
    s.vao();
    s.attrib_f32(0, 4, &ring(3));
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
}

fn triangles_es(s: &mut Sc) {
    s.step("program");
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS_ES), (GL_FRAGMENT_SHADER, FS_RED_ES)]);
    glUseProgram(&mut s.c, p);
    s.vao();
    s.attrib_f32(0, 4, &ring(3));
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
    glDrawArraysInstanced(&mut s.c, GL_TRIANGLES, 0, 3, 2);
}

fn index_bytes(ty: GLenum, idx: &[u32]) -> Vec<u8> {
    match ty {
        GL_UNSIGNED_BYTE => idx.iter().map(|v| *v as u8).collect(),
        GL_UNSIGNED_SHORT => idx.iter().flat_map(|v| (*v as u16).to_le_bytes()).collect(),
        _ => idx.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

fn restart(s: &mut Sc, mode: GLenum, ty: GLenum, fixed: bool, indirect_cmd: bool) {
    s.step("setup");
    let rv: u32 = match ty {
        GL_UNSIGNED_BYTE => 0xff,
        GL_UNSIGNED_SHORT => 0xffff,
        _ => 0xffff_ffff,
    };
    let rv = if fixed { rv } else { 7 };
    // Two runs separated by a restart index (and a trailing one).
    let idx = [0, 1, 2, 3, rv, 4, 5, 6, rv, 8, 9, 10, 11];
    // The command of the indirect draw is written by the GPU: a command uploaded from the CPU is known to the
    // engine, which draws it directly (TS `drawElementsIndirect`), so only a GPU-written one reaches the rewrite.
    if indirect_cmd {
        s.gpu_command(&[idx.len() as u32, 1, 0, 0, 0]);
    }
    pos_program(s);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    s.buffer(GL_ELEMENT_ARRAY_BUFFER, &index_bytes(ty, &idx));
    if fixed {
        s.en(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    } else {
        s.en(GL_PRIMITIVE_RESTART);
        glPrimitiveRestartIndex(&mut s.c, rv);
    }
    if indirect_cmd {
        s.target16();
        s.step("draw direct (reference)");
        // SAFETY: with an element buffer bound the pointer is an offset.
        unsafe { glDrawElements(&mut s.c, mode, idx.len() as i32, ty, std::ptr::null()) };
        let reference = s.read_target();
        s.clear_target();
        s.step("draw indirect (GPU command)");
        // SAFETY: with a draw indirect buffer bound the pointer is an offset.
        unsafe { glDrawElementsIndirect(&mut s.c, mode, ty, std::ptr::null()) };
        let got = s.read_target();
        s.expect_same_pixels("indirect draw with primitive restart", &reference, &got);
    } else {
        s.step("draw");
        // SAFETY: with an element buffer bound the pointer is an offset.
        unsafe { glDrawElements(&mut s.c, mode, idx.len() as i32, ty, std::ptr::null()) };
    }
}

fn adjacency(s: &mut Sc, mode: GLenum, indirect_cmd: bool) {
    s.step("setup");
    let count = 12;
    // A GPU-written command (see `restart`): the engine rewrites it on the GPU.
    if indirect_cmd {
        s.gpu_command(&[count as u32, 1, 0, 0]);
    }
    pos_program(s);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    if indirect_cmd {
        s.target16();
        s.step("draw arrays (reference)");
        glDrawArrays(&mut s.c, mode, 0, count);
        let reference = s.read_target();
        s.clear_target();
        s.step("draw indirect (GPU command)");
        // SAFETY: with a draw indirect buffer bound the pointer is an offset.
        unsafe { glDrawArraysIndirect(&mut s.c, mode, std::ptr::null()) };
        let got = s.read_target();
        s.expect_same_pixels("indirect adjacency draw without a geometry shader", &reference, &got);
    } else {
        s.step("draw");
        glDrawArrays(&mut s.c, mode, 0, count);
    }
}

fn indirect(s: &mut Sc, indexed: bool, n: usize, count_buffer: bool) {
    s.step("setup");
    pos_program(s);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    if indexed {
        s.element_u16(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    }
    let mut words: Vec<u32> = Vec::new();
    for i in 0..n as u32 {
        if indexed {
            words.extend([3, 1, i, 0, 0]);
        } else {
            words.extend([3, 1, i, 0]);
        }
    }
    let stride = if indexed { 20 } else { 16 };
    s.buffer(GL_DRAW_INDIRECT_BUFFER, &u32_bytes(&words));
    if count_buffer {
        s.buffer(GL_PARAMETER_BUFFER, &u32_bytes(&[n as u32 - 1, 0, 0, 0]));
    }
    s.step("draw");
    match (indexed, count_buffer, n) {
        (false, false, 1) => unsafe { glDrawArraysIndirect(&mut s.c, GL_TRIANGLES, std::ptr::null()) },
        (true, false, 1) => unsafe { glDrawElementsIndirect(&mut s.c, GL_TRIANGLES, GL_UNSIGNED_SHORT, std::ptr::null()) },
        (false, false, _) => unsafe { glMultiDrawArraysIndirect(&mut s.c, GL_TRIANGLES, std::ptr::null::<c_void>(), n as i32, stride) },
        (true, false, _) => unsafe { glMultiDrawElementsIndirect(&mut s.c, GL_TRIANGLES, GL_UNSIGNED_SHORT, std::ptr::null::<c_void>(), n as i32, stride) },
        (false, true, _) => glMultiDrawArraysIndirectCount(&mut s.c, GL_TRIANGLES, std::ptr::null::<c_void>(), 0, n as i32, stride),
        (true, true, _) => glMultiDrawElementsIndirectCount(&mut s.c, GL_TRIANGLES, GL_UNSIGNED_SHORT, std::ptr::null::<c_void>(), 0, n as i32, stride),
    }
}

/// The command of the draw is written by a compute shader: the draw runs on a GPU-only command.
fn gpu_written_command(s: &mut Sc) {
    s.step("setup");
    let cs = "#version 450\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer C { uint cmd[]; };\nvoid main() { cmd[0] = 6u; cmd[1] = 2u; cmd[2] = 0u; cmd[3] = 0u; }\n";
    let cp = s.program(&[(GL_COMPUTE_SHADER, cs)]);
    let cmd = s.buffer_empty(GL_DRAW_INDIRECT_BUFFER, 64);
    glBindBufferBase(&mut s.c, GL_SHADER_STORAGE_BUFFER, 0, cmd);
    glUseProgram(&mut s.c, cp);
    glDispatchCompute(&mut s.c, 1, 1, 1);
    glMemoryBarrier(&mut s.c, GL_COMMAND_BARRIER_BIT);
    pos_program(s);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    glBindBuffer(&mut s.c, GL_DRAW_INDIRECT_BUFFER, cmd);
    s.step("draw lines adjacency (rewritten, GPU command)");
    // SAFETY: with a draw indirect buffer bound the pointer is an offset.
    unsafe { glDrawArraysIndirect(&mut s.c, GL_TRIANGLE_FAN, std::ptr::null()) };
    s.step("draw triangles");
    unsafe { glDrawArraysIndirect(&mut s.c, GL_TRIANGLES, std::ptr::null()) };
}

fn instanced(s: &mut Sc) {
    s.step("setup");
    let vs = "#version 450\nlayout(location = 0) in vec4 pos;\nlayout(location = 1) in vec2 off;\nvoid main() { gl_Position = pos + vec4(off, 0.0, 0.0); }\n";
    let p = s.program(&[(GL_VERTEX_SHADER, vs), (GL_FRAGMENT_SHADER, FS_RED)]);
    glUseProgram(&mut s.c, p);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    s.attrib_f32(1, 2, &[0.0, 0.0, 0.1, 0.0, 0.2, 0.0, 0.3, 0.0]);
    glVertexAttribDivisor(&mut s.c, 1, 1);
    s.step("draw");
    glDrawArraysInstancedBaseInstance(&mut s.c, GL_TRIANGLES, 0, 3, 3, 1);
}

fn multi_draw(s: &mut Sc) {
    s.step("setup");
    pos_program(s);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    s.step("draw");
    let first = [0, 3, 6];
    let count = [3, 3, 3];
    // SAFETY: both arrays hold 3 entries.
    unsafe { glMultiDrawArrays(&mut s.c, GL_TRIANGLES, first.as_ptr(), count.as_ptr(), 3) };
}

fn pipeline_stats(s: &mut Sc) {
    s.step("setup");
    let targets = [
        GL_VERTICES_SUBMITTED,
        GL_PRIMITIVES_SUBMITTED,
        GL_VERTEX_SHADER_INVOCATIONS,
        GL_CLIPPING_INPUT_PRIMITIVES,
        GL_CLIPPING_OUTPUT_PRIMITIVES,
        GL_FRAGMENT_SHADER_INVOCATIONS,
        GL_COMPUTE_SHADER_INVOCATIONS,
        GL_TESS_CONTROL_SHADER_PATCHES,
        GL_TESS_EVALUATION_SHADER_INVOCATIONS,
        GL_GEOMETRY_SHADER_INVOCATIONS,
        GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED,
    ];
    let mut ids = [0u32; 11];
    // SAFETY: `ids` holds 11 names.
    unsafe { glGenQueries(&mut s.c, 11, ids.as_mut_ptr()) };
    pos_program(s);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    for (t, id) in targets.iter().zip(ids) {
        glBeginQuery(&mut s.c, *t, id);
    }
    s.step("draws under the queries");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 6);
    s.element_u16(&[0, 1, 2, 3, 4, 5]);
    // SAFETY: with an element buffer bound the pointer is an offset.
    unsafe { glDrawElements(&mut s.c, GL_TRIANGLE_STRIP, 6, GL_UNSIGNED_SHORT, std::ptr::null()) };
    for t in targets {
        glEndQuery(&mut s.c, t);
    }
    s.step("results");
    for id in ids {
        let mut r = 0u32;
        // SAFETY: valid out pointer.
        unsafe { glGetQueryObjectuiv(&mut s.c, id, GL_QUERY_RESULT, &mut r) };
    }
    // Pipeline statistics around a geometry-shader draw.
    let gs = "#version 450\nlayout(triangles) in;\nlayout(triangle_strip, max_vertices = 3) out;\nvoid main() { for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); } EndPrimitive(); }\n";
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_GEOMETRY_SHADER, gs), (GL_FRAGMENT_SHADER, FS_RED)]);
    glUseProgram(&mut s.c, p);
    for (t, id) in targets.iter().zip(ids) {
        glBeginQuery(&mut s.c, *t, id);
    }
    s.step("geometry draw under the queries");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 6);
    for t in targets {
        glEndQuery(&mut s.c, t);
    }
    for id in ids {
        let mut r = 0u32;
        // SAFETY: valid out pointer.
        unsafe { glGetQueryObjectuiv(&mut s.c, id, GL_QUERY_RESULT, &mut r) };
    }
}

fn queries(s: &mut Sc) {
    s.step("setup");
    let mut ids = [0u32; 4];
    // SAFETY: `ids` holds 4 names.
    unsafe { glGenQueries(&mut s.c, 4, ids.as_mut_ptr()) };
    pos_program(s);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    // One occlusion query at a time (TS `beginQuery`: WebGPU has one occlusion query per pass); the primitives
    // generated query runs alongside.
    glBeginQuery(&mut s.c, GL_SAMPLES_PASSED, ids[0]);
    glBeginQuery(&mut s.c, GL_PRIMITIVES_GENERATED, ids[1]);
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 6);
    glEndQuery(&mut s.c, GL_SAMPLES_PASSED);
    glEndQuery(&mut s.c, GL_PRIMITIVES_GENERATED);
    glBeginQuery(&mut s.c, GL_ANY_SAMPLES_PASSED, ids[2]);
    s.step("draw under the any samples passed query");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 6);
    glEndQuery(&mut s.c, GL_ANY_SAMPLES_PASSED);
    for id in &ids[..3] {
        let mut r = 0u32;
        // SAFETY: valid out pointer.
        unsafe { glGetQueryObjectuiv(&mut s.c, *id, GL_QUERY_RESULT, &mut r) };
    }
}

fn xfb(s: &mut Sc, draw_mode: GLenum, capture: GLenum, interleaved: bool) {
    s.step("setup");
    let vs = "#version 450\nlayout(location = 0) in vec4 pos;\nout vec4 o1;\nout float o2;\nvoid main() { o1 = pos * 2.0; o2 = pos.x; gl_Position = pos; }\n";
    let p = s.xfb_program(&[(GL_VERTEX_SHADER, vs), (GL_FRAGMENT_SHADER, FS_RED)], &["o1", "o2"], if interleaved { GL_INTERLEAVED_ATTRIBS } else { GL_SEPARATE_ATTRIBS });
    glUseProgram(&mut s.c, p);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    let b0 = s.buffer_empty(GL_TRANSFORM_FEEDBACK_BUFFER, 4096);
    glBindBufferBase(&mut s.c, GL_TRANSFORM_FEEDBACK_BUFFER, 0, b0);
    if !interleaved {
        let b1 = s.buffer_empty(GL_TRANSFORM_FEEDBACK_BUFFER, 4096);
        glBindBufferBase(&mut s.c, GL_TRANSFORM_FEEDBACK_BUFFER, 1, b1);
    }
    let mut q = 0u32;
    // SAFETY: valid out pointer.
    unsafe { glGenQueries(&mut s.c, 1, &mut q) };
    glBeginQuery(&mut s.c, GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, q);
    glBeginTransformFeedback(&mut s.c, capture);
    s.step("draw");
    glDrawArrays(&mut s.c, draw_mode, 0, 6);
    s.element_u16(&[0, 1, 2, 3, 4, 5]);
    // SAFETY: with an element buffer bound the pointer is an offset.
    unsafe { glDrawElements(&mut s.c, draw_mode, 6, GL_UNSIGNED_SHORT, std::ptr::null()) };
    glEndTransformFeedback(&mut s.c);
    glEndQuery(&mut s.c, GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    let mut r = 0u32;
    // SAFETY: valid out pointer.
    unsafe { glGetQueryObjectuiv(&mut s.c, q, GL_QUERY_RESULT, &mut r) };
    s.read_words(GL_TRANSFORM_FEEDBACK_BUFFER, b0, 8);
}

fn xfb_draw(s: &mut Sc) {
    s.step("setup");
    let vs = "#version 450\nlayout(location = 0) in vec4 pos;\nout vec4 o1;\nvoid main() { o1 = pos; gl_Position = pos; }\n";
    let p = s.xfb_program(&[(GL_VERTEX_SHADER, vs), (GL_FRAGMENT_SHADER, FS_RED)], &["o1"], GL_INTERLEAVED_ATTRIBS);
    glUseProgram(&mut s.c, p);
    s.vao();
    s.attrib_f32(0, 4, &ring(16));
    let mut t = 0u32;
    // SAFETY: valid out pointer.
    unsafe { glGenTransformFeedbacks(&mut s.c, 1, &mut t) };
    glBindTransformFeedback(&mut s.c, GL_TRANSFORM_FEEDBACK, t);
    let b0 = s.buffer_empty(GL_TRANSFORM_FEEDBACK_BUFFER, 4096);
    glBindBufferBase(&mut s.c, GL_TRANSFORM_FEEDBACK_BUFFER, 0, b0);
    glBeginTransformFeedback(&mut s.c, GL_TRIANGLES);
    s.step("capture");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 6);
    glEndTransformFeedback(&mut s.c);
    s.step("draw from the captured vertices");
    // The captured buffer feeds the next draw as a vertex array.
    glBindBuffer(&mut s.c, GL_ARRAY_BUFFER, b0);
    // SAFETY: with an array buffer bound the pointer is an offset.
    unsafe { glVertexAttribPointer(&mut s.c, 0, 4, GL_FLOAT, 0, 0, std::ptr::null()) };
    glDrawTransformFeedback(&mut s.c, GL_TRIANGLES, t);
}
