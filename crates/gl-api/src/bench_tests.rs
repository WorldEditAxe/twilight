//! Measures the exported GL ABI with a null provider. Match the real drawcalls benchmark's shaders, FBO, vertex
//! layout and indirect entry-point calls; all provider execution is excluded. Run release, pinned, serially:
//! cargo test --release -p gl-api callbench_api -- --ignored --nocapture --test-threads=1

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use gl_core::enums::*;

use crate::{gen::{commands::proc_address, entry::*}, runtime};

#[test]
#[ignore]
fn callbench_api() {
    let adapter = Arc::new(gpu::testing::NullAdapter::default());
    let handle = runtime::create_context(adapter.clone(), &gl_core::ContextAttribs::default(), 0).unwrap();
    runtime::with_context(handle, |c| {
        let p = c.create_program();
        for (ty, source) in [
            (GL_VERTEX_SHADER, "#version 460 core\nlayout(location = 0) in vec4 in_pos;\nvoid main() { gl_Position = in_pos; }\n"),
            (GL_FRAGMENT_SHADER, "#version 460 core\nlayout(location = 0) uniform vec4 u_color;\nlayout(location = 0) out vec4 frag;\nvoid main() { frag = u_color; }\n"),
        ] {
            let shader = c.create_shader(ty).unwrap();
            c.shader_source(shader, 1, &[source.into()]).unwrap();
            c.compile_shader(shader).unwrap();
            c.attach_shader(p, shader).unwrap();
        }
        c.link_program(p).unwrap();
        c.use_program(p).unwrap();
        let buffer = c.create_buffers(1).unwrap()[0];
        c.buffer_data(gl_core::buffers::BufRef::Named(buffer), 48, Some(&[0; 48]), GL_STATIC_DRAW).unwrap();
        let vao = c.create_vertex_arrays(1).unwrap()[0];
        c.vertex_array_vertex_buffer(vao, 0, buffer, 0, 16).unwrap();
        c.vertex_array_attrib_format(vao, 0, 4, GL_FLOAT, false, 0, false, false).unwrap();
        c.enable_vertex_array_attrib(vao, 0, true).unwrap();
        c.bind_vertex_array(vao).unwrap();
        let elements = c.create_buffers(1).unwrap()[0];
        c.buffer_data(gl_core::buffers::BufRef::Named(elements), 12, Some(&[0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]), GL_STATIC_DRAW).unwrap();
        c.vertex_array_element_buffer(vao, elements).unwrap();
        let texture = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
        c.tex_storage(2, gl_core::textures::TexRef::Named(texture), 1, GL_RGBA8, 64, 64, 1).unwrap();
        let fbo = c.create_framebuffers(1).unwrap()[0];
        c.named_framebuffer_texture(fbo, GL_COLOR_ATTACHMENT0, texture, 0, None, gl_core::framebuffers::TexAttach::Texture, "glNamedFramebufferTexture").unwrap();
        c.bind_framebuffer(GL_FRAMEBUFFER, fbo).unwrap();
        c.viewport(0.0, 0.0, 64.0, 64.0).unwrap();
    }).unwrap();
    assert!(runtime::make_current(handle));
    let n = std::env::var("CALLBENCH_N").ok().and_then(|s| s.parse().ok()).unwrap_or(100_000usize);
    let rounds = std::env::var("CALLBENCH_ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(11usize);
    // SAFETY: proc_address returns these exported entry points with precisely these GL ABI signatures.
    let draw: unsafe extern "system" fn(u32, i32, i32) = unsafe { std::mem::transmute(proc_address(b"glDrawArrays")) };
    // SAFETY: the signature agrees with glUniform4f.
    let uniform: unsafe extern "system" fn(i32, f32, f32, f32, f32) = unsafe { std::mem::transmute(proc_address(b"glUniform4f")) };
    // SAFETY: these signatures agree with the exported indexed and instanced entry points.
    let elements: unsafe extern "system" fn(u32, i32, u32, *const std::ffi::c_void) = unsafe { std::mem::transmute(proc_address(b"glDrawElements")) };
    // SAFETY: the signature agrees with glDrawArraysInstanced.
    let instanced: unsafe extern "system" fn(u32, i32, i32, i32) = unsafe { std::mem::transmute(proc_address(b"glDrawArraysInstanced")) };
    for (name, calls) in [("draw_arrays", 1), ("draw_elements", 1), ("draw_instanced_1", 1), ("draw_instanced_64", 1), ("uniform_only", 1), ("draw_uniform", 2)] {
        let draw = black_box(draw);
        let uniform = black_box(uniform);
        let elements = black_box(elements);
        let instanced = black_box(instanced);
        let mut samples = Vec::new();
        for round in 0..=rounds {
            // SAFETY: plain value arguments; the context and uniform location are valid.
            unsafe { glFinish(); }
            adapter.clear_submitted();
            let start = Instant::now();
            for i in 0..n {
                // SAFETY: plain value arguments; vertex data has three vertices and location 0 is vec4.
                unsafe {
                    match name {
                        "draw_elements" => elements(GL_TRIANGLES, 3, GL_UNSIGNED_INT, std::ptr::null()),
                        "draw_instanced_1" => instanced(GL_TRIANGLES, 0, 3, 1),
                        "draw_instanced_64" => instanced(GL_TRIANGLES, 0, 3, 64),
                        "uniform_only" => uniform(0, (i & 1) as f32, 0.5, 0.25, 1.0),
                        "draw_uniform" => { uniform(0, (i & 1) as f32, 0.5, 0.25, 1.0); draw(GL_TRIANGLES, 0, 3); }
                        _ => draw(GL_TRIANGLES, 0, 3),
                    }
                }
            }
            let issue = start.elapsed().as_nanos() as f64 / (n * calls) as f64;
            // SAFETY: no pointer arguments; submitted work is recorded by the null provider only.
            unsafe { glFinish(); assert_eq!(glGetError(), GL_NO_ERROR); }
            adapter.clear_submitted();
            if round != 0 { samples.push(issue); }
        }
        samples.sort_by(f64::total_cmp);
        println!("callbench_api {name} provider=null n={n} rounds={rounds} median={:.3} min={:.3} max={:.3} ns/call", samples[rounds / 2], samples[0], samples[rounds - 1]);
    }
    assert!(runtime::make_current(0));
    assert!(runtime::destroy_context(handle));
}
