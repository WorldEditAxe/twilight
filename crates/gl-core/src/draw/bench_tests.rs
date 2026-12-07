//! Call-overhead micro benchmarks on the null adapter: the CPU cost of the draw path with no GPU behind it (Dawn's
//! own cost is not in these figures). All tests are `#[ignore]`d except the last one, a regression test of the draw
//! path's cost (it compares two timings, so it needs no quiet machine). Run the benchmarks with
//!
//!     cargo test --release -p gl-core callbench -- --ignored --nocapture --test-threads=1
//!
//! `CALLBENCH_N` sets the iterations per round (default 20000), `CALLBENCH_ROUNDS` the rounds (default 7). Under
//! `valgrind --tool=callgrind` use a small N (2000) and one round.

use std::sync::Arc;
use std::time::Instant;

use super::*;
use crate::buffers::BufRef;
use crate::context::test_context;
use crate::enums::*;
use crate::programs::uniforms::UniformValues;

const VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nlayout(location = 0) uniform vec4 u;\nout vec4 v;\nvoid main() { v = pos + u; gl_Position = pos; }\n";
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

/// A context with `programs` linked programs (the first in use) and a vertex buffer feeding attribute 0.
fn setup(programs: usize) -> (Context, Arc<gpu::testing::NullAdapter>, Vec<u32>) {
    setup_with(VS, FS, programs)
}

/// [`setup`] for programs of the given shader sources.
fn setup_with(vs: &str, fs_src: &str, programs: usize) -> (Context, Arc<gpu::testing::NullAdapter>, Vec<u32>) {
    let (mut c, a) = test_context();
    let ps: Vec<u32> = (0..programs)
        .map(|i| {
            // Distinct sources: each program is its own link and its own modules.
            let fs = format!("{fs_src}// {i}\n");
            program(&mut c, vs, &fs)
        })
        .collect();
    c.use_program(ps[0]).unwrap();
    let b = c.create_buffers(1).unwrap()[0];
    c.buffer_data(BufRef::Named(b), 3 * 16, Some(&[0u8; 48]), GL_STATIC_DRAW).unwrap();
    // A real vertex array (as an application's: all of its slots), not the test stub.
    let vao = c.create_vertex_arrays(1).unwrap()[0];
    c.vertex_array_vertex_buffer(vao, 0, b, 0, 16).unwrap();
    c.vertex_array_attrib_format(vao, 0, 4, GL_FLOAT, false, 0, false, false).unwrap();
    c.vertex_array_attrib_binding(vao, 0, 0).unwrap();
    c.enable_vertex_array_attrib(vao, 0, true).unwrap();
    c.bind_vertex_array(vao).unwrap();
    (c, a, ps)
}

/// [`api_call`] for a command the dispatcher classifies as one that leaves draw templates valid (binds, uniforms, draws).
fn api_call_template_safe(c: &mut Context, preserve: bool, call: impl FnOnce(&mut Context) -> crate::GlResult<()>) {
    c.begin_gl_command_full(preserve, false, true);
    let result = call(c);
    c.record(result.clone());
    c.end_gl_command();
    result.unwrap();
}

/// Exercise the same command boundary and result recording as the GL API dispatcher.
fn api_call(c: &mut Context, preserve: bool, call: impl FnOnce(&mut Context) -> crate::GlResult<()>) {
    c.begin_gl_command(preserve);
    let result = call(c);
    c.record(result.clone());
    c.end_gl_command();
    result.unwrap();
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Runs `body(i)` `n` times per round for the rounds, submitting the recorded work now and then; prints the median
/// and the minimum ns per call (`calls` GL calls per iteration).
fn bench(name: &str, calls: usize, c: &mut Context, a: &gpu::testing::NullAdapter, mut body: impl FnMut(&mut Context, usize)) {
    let n = env_usize("CALLBENCH_N", 20000);
    let rounds = env_usize("CALLBENCH_ROUNDS", 7);
    // Warm-up: pipelines, modules and caches are built here.
    for i in 0..n.min(200) {
        body(c, i);
    }
    c.submit();
    a.clear_submitted();
    let mut per_call = Vec::new();
    for _ in 0..rounds {
        let t = Instant::now();
        for i in 0..n {
            body(c, i);
            if i % 256 == 255 {
                c.submit();
                a.clear_submitted();
            }
        }
        let dt = t.elapsed();
        c.submit();
        a.clear_submitted();
        per_call.push(dt.as_nanos() as f64 / (n * calls) as f64);
    }
    per_call.sort_by(|x, y| x.partial_cmp(y).unwrap());
    println!("callbench {name:<28} median {:>9.1} ns/call   min {:>9.1}", per_call[per_call.len() / 2], per_call[0]);
}

#[test]
#[ignore]
fn callbench_draw_arrays() {
    let (mut c, a, _) = setup(1);
    bench("draw_arrays", 1, &mut c, &a, |c, _| api_call(c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3)));
}

#[test]
#[ignore]
fn callbench_draw_uniform() {
    let (mut c, a, ps) = setup(1);
    let loc = c.get_uniform_location(ps[0], "u").unwrap();
    bench("draw_uniform", 2, &mut c, &a, |c, i| {
        let v = [i as f32, 0.0, 0.0, 1.0];
        api_call(c, true, |c| c.uniform(loc, 1, UniformValues::F32(&v), 4, "glUniform4fv"));
        api_call(c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3));
    });
}

#[test]
#[ignore]
fn callbench_uniform_only() {
    let (mut c, a, ps) = setup(1);
    let loc = c.get_uniform_location(ps[0], "u").unwrap();
    bench("uniform_only", 1, &mut c, &a, |c, i| {
        let v = [i as f32, 0.0, 0.0, 1.0];
        api_call(c, true, |c| c.uniform(loc, 1, UniformValues::F32(&v), 4, "glUniform4fv"));
    });
}

#[test]
#[ignore]
fn callbench_draw_bind_program() {
    let (mut c, a, ps) = setup(4);
    bench("draw_bind_program", 2, &mut c, &a, |c, i| {
        api_call(c, false, |c| c.use_program(ps[i % 4]));
        api_call(c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3));
    });
}

#[test]
#[ignore]
fn callbench_draw_bind_vao() {
    let (mut c, a, _) = setup(1);
    // Eight arrays over the same buffer (what `examples/drawcalls` cycles through).
    let b = c.create_buffers(1).unwrap()[0];
    c.buffer_data(BufRef::Named(b), 3 * 16, Some(&[0u8; 48]), GL_STATIC_DRAW).unwrap();
    let vaos = c.create_vertex_arrays(8).unwrap();
    for &v in &vaos {
        c.vertex_array_vertex_buffer(v, 0, b, 0, 16).unwrap();
        c.vertex_array_attrib_format(v, 0, 4, GL_FLOAT, false, 0, false, false).unwrap();
        c.vertex_array_attrib_binding(v, 0, 0).unwrap();
        c.enable_vertex_array_attrib(v, 0, true).unwrap();
    }
    bench("draw_bind_vao", 2, &mut c, &a, |c, i| {
        api_call(c, false, |c| c.bind_vertex_array(vaos[i & 7]));
        api_call(c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3));
    });
}

#[test]
#[ignore]
fn callbench_draw_state_toggle() {
    let (mut c, a, _) = setup(1);
    bench("draw_state_toggle", 4, &mut c, &a, |c, i| {
        if i % 2 == 0 {
            api_call(c, false, |c| c.enable(GL_BLEND));
        } else {
            api_call(c, false, |c| c.disable(GL_BLEND));
        }
        api_call(c, false, |c| c.viewport(0.0, 0.0, (32 + i % 2 * 32) as f32, 64.0));
        api_call(c, false, |c| c.enable(GL_DEPTH_TEST));
        api_call(c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3));
    });
}

#[test]
#[ignore]
fn callbench_multi_draw_arrays() {
    let (mut c, a, _) = setup(1);
    let first = [0i32; 16];
    let count = [3i32; 16];
    bench("multi_draw_arrays_x16", 16, &mut c, &a, |c, _| api_call(c, false, |c| c.multi_draw_arrays(GL_TRIANGLES, Some(&first), &count, 16)));
}

#[test]
#[ignore]
fn callbench_state_only() {
    let (mut c, a, _) = setup(1);
    bench("state_only", 5, &mut c, &a, |c, i| {
        api_call(c, false, |c| c.enable(GL_BLEND));
        api_call(c, false, |c| c.disable(GL_BLEND));
        api_call(c, false, |c| c.viewport(0.0, 0.0, (32 + i % 8) as f32, 64.0));
        api_call(c, false, |c| { c.blend_color(0.1, 0.2, 0.3, 0.4); Ok(()) });
        api_call(c, false, |c| { c.clear_color(0.1, 0.2, 0.3, 0.4); Ok(()) });
    });
}

const TEX_VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nout vec2 uv;\nvoid main() { uv = pos.xy; gl_Position = pos; }\n";
const TEX_FS: &str = "#version 450\nlayout(binding = 0) uniform sampler2D tex;\nin vec2 uv;\nlayout(location = 0) out vec4 c;\nvoid main() { c = texture(tex, uv); }\n";

#[test]
#[ignore]
fn callbench_draw_textured() {
    use crate::textures::{ParamVariant, TexRef};
    let (mut c, a, _) = setup_with(TEX_VS, TEX_FS, 1);
    let ts = c.gen_textures(2).unwrap();
    for &t in &ts {
        c.bind_texture(GL_TEXTURE_2D, t).unwrap();
        c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, GL_RGBA8, 4, 4, 1).unwrap();
        c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_MIN_FILTER, &[GL_LINEAR as f64], ParamVariant::I).unwrap();
    }
    bench("draw_textured", 2, &mut c, &a, |c, i| {
        api_call(c, false, |c| c.bind_texture(GL_TEXTURE_2D, ts[i % 2]));
        api_call(c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3));
    });
}

const UBO_VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nlayout(std140, binding = 1) uniform Blk { vec4 u; };\nout vec4 v;\nvoid main() { v = pos + u; gl_Position = pos; }\n";

#[test]
#[ignore]
fn callbench_draw_ubo() {
    let (mut c, a, _) = setup_with(UBO_VS, FS, 1);
    let b = c.create_buffers(1).unwrap()[0];
    c.buffer_data(BufRef::Named(b), 1024, Some(&[0u8; 1024]), GL_DYNAMIC_DRAW).unwrap();
    bench("draw_ubo", 2, &mut c, &a, |c, i| {
        api_call(c, false, |c| c.bind_buffer_range(GL_UNIFORM_BUFFER, 1, b, (i % 2 * 256) as i64, 64));
        api_call(c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3));
    });
}

/// Draws into a texture-backed framebuffer (what applications and `examples/drawcalls` do), not the default one.
#[test]
#[ignore]
fn callbench_draw_fbo() {
    use crate::framebuffers::TexAttach;
    use crate::textures::TexRef;
    let (mut c, a, _) = setup(1);
    let t = c.gen_textures(1).unwrap()[0];
    c.bind_texture(GL_TEXTURE_2D, t).unwrap();
    c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, GL_RGBA8, 64, 64, 1).unwrap();
    let f = c.create_framebuffers(1).unwrap()[0];
    c.named_framebuffer_texture(f, GL_COLOR_ATTACHMENT0, t, 0, None, TexAttach::Texture, "glNamedFramebufferTexture").unwrap();
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    bench("draw_fbo", 1, &mut c, &a, |c, _| api_call(c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3)));
}

/// The draw of `examples/drawcalls` (`draw_arrays`): its shaders (the fragment color is a uniform set once), its
/// 64x64 texture framebuffer, one vertex buffer.
#[test]
#[ignore]
fn callbench_draw_real() {
    use crate::framebuffers::TexAttach;
    use crate::textures::TexRef;
    const REAL_VS: &str = "#version 460 core\nlayout(location = 0) in vec4 in_pos;\nvoid main() { gl_Position = in_pos; }\n";
    const REAL_FS: &str = "#version 460 core\nlayout(location = 0) uniform vec4 u_color;\nlayout(location = 0) out vec4 frag;\nvoid main() { frag = u_color; }\n";
    let (mut c, a, ps) = setup_with(REAL_VS, REAL_FS, 1);
    let t = c.create_textures(GL_TEXTURE_2D, 1).unwrap()[0];
    c.tex_storage(2, TexRef::Named(t), 1, GL_RGBA8, 64, 64, 1).unwrap();
    let f = c.create_framebuffers(1).unwrap()[0];
    c.named_framebuffer_texture(f, GL_COLOR_ATTACHMENT0, t, 0, None, TexAttach::Texture, "glNamedFramebufferTexture").unwrap();
    c.bind_framebuffer(GL_FRAMEBUFFER, f).unwrap();
    let loc = c.get_uniform_location(ps[0], "u_color").unwrap();
    c.uniform(loc, 1, UniformValues::F32(&[0.25, 0.5, 0.75, 1.0]), 4, "glUniform4fv").unwrap();
    bench("draw_real", 1, &mut c, &a, |c, _| api_call(c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3)));
}

/// The cost of the first use of the shaders `$CALLBENCH_SHADERS/NAME.vert` and `NAME.frag` (the expanded sources of a real
/// application; the test does nothing when the variable is not set): glCompileShader of both, glLinkProgram, then the first
/// glDrawArrays with the program (which builds the WGSL modules and the pipeline). Prints the time of each step and the
/// size of the WGSL; `CALLBENCH_WGSL_OUT` names a directory that gets the WGSL modules. Under callgrind the inclusive costs
/// of `compile_glsl`, `link_program` and `stage_module_with` are the steps.
fn first_use_cost(name: &str) {
    let Ok(dir) = std::env::var("CALLBENCH_SHADERS") else { return };
    let read = |ext: &str| std::fs::read_to_string(format!("{dir}/{name}.{ext}")).unwrap();
    let (vs, fs) = (read("vert"), read("frag"));
    let (mut c, a) = test_context();
    let t0 = Instant::now();
    let mut sh = |ty, src: &str| {
        let s = c.create_shader(ty).unwrap();
        c.shader_source(s, 1, &[src.to_string()]).unwrap();
        c.compile_shader(s).unwrap();
        assert_eq!(c.get_shader_iv(s, GL_COMPILE_STATUS).unwrap(), 1, "{}", c.get_shader_info_log(s).unwrap());
        s
    };
    let v = sh(GL_VERTEX_SHADER, &vs);
    let f = sh(GL_FRAGMENT_SHADER, &fs);
    let t1 = Instant::now();
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    c.link_program(p).unwrap();
    assert_eq!(c.get_program_iv(p, GL_LINK_STATUS).unwrap().as_slice()[0], crate::Value::Int(1), "{}", c.get_program_info_log(p).unwrap());
    let t2 = Instant::now();
    c.use_program(p).unwrap();
    let vao = c.create_vertex_arrays(1).unwrap()[0];
    c.bind_vertex_array(vao).unwrap();
    let r = api_call_result(&mut c, |c| c.draw_arrays(GL_TRIANGLES, 0, 3));
    let t3 = Instant::now();
    c.submit();
    let wgsl = a.shaders();
    println!(
        "callbench first_use {name}: compile {:.1} ms, link {:.1} ms, first draw {:.1} ms (draw result {:?}); {} WGSL modules, {} bytes",
        (t1 - t0).as_secs_f64() * 1e3,
        (t2 - t1).as_secs_f64() * 1e3,
        (t3 - t2).as_secs_f64() * 1e3,
        r.err().map(|e| e.message),
        wgsl.len(),
        wgsl.iter().map(|w| w.len()).sum::<usize>()
    );
    if let Ok(out) = std::env::var("CALLBENCH_WGSL_OUT") {
        for (i, w) in wgsl.iter().enumerate() {
            std::fs::write(format!("{out}/{name}.{i}.wgsl"), w).unwrap();
        }
    }
}

fn api_call_result(c: &mut Context, call: impl FnOnce(&mut Context) -> crate::GlResult<()>) -> crate::GlResult<()> {
    c.begin_gl_command(true);
    let result = call(c);
    c.record(result.clone());
    c.end_gl_command();
    result
}

#[test]
#[ignore]
fn callbench_first_use_mid() {
    first_use_cost("mid");
}

#[test]
#[ignore]
fn callbench_first_use_large() {
    first_use_cost("large");
}

#[test]
#[ignore]
fn callbench_first_use_fracture() {
    first_use_cost("fracture");
}

#[test]
#[ignore]
fn callbench_first_use_small() {
    first_use_cost("small");
}

const SSBO_VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nlayout(std430, binding = 0) readonly buffer Blk { vec4 d[]; };\nout vec4 v;\nvoid main() { v = pos + d[0]; gl_Position = pos; }\n";

/// Seconds per draw (best of three rounds) of a program reading a shader storage buffer of `bytes` bytes that has a CPU copy.
fn storage_draw_seconds(bytes: usize) -> f64 {
    let (mut c, a, _) = setup_with(SSBO_VS, FS, 1);
    let b = c.create_buffers(1).unwrap()[0];
    c.buffer_data(BufRef::Named(b), bytes as _, Some(&vec![0u8; bytes]), GL_DYNAMIC_DRAW).unwrap();
    c.bind_buffer_base(GL_SHADER_STORAGE_BUFFER, 0, b).unwrap();
    {
        let t = c.share.lock();
        let buf = t.buffers.get(b).unwrap();
        assert!(buf.shadow_valid && buf.shadow.len() == bytes, "the buffer needs a CPU copy for this test to mean anything");
    }
    for _ in 0..20 {
        api_call(&mut c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3));
    }
    c.submit();
    a.clear_submitted();
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t = Instant::now();
        for i in 0..40 {
            api_call(&mut c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3));
            if i % 16 == 15 {
                c.submit();
                a.clear_submitted();
            }
        }
        best = best.min(t.elapsed().as_secs_f64() / 40.0);
        c.submit();
        a.clear_submitted();
    }
    best
}

/// Binding a buffer to a draw must not copy it: the CPU copy of a buffer was once cloned at every draw (7 ms per draw for the
/// 64 MB mesh pool of a voxel demo, which ran at 1 fps), so a large storage buffer cost milliseconds more per draw than a small one.
#[test]
fn a_large_storage_buffer_costs_no_more_per_draw_than_a_small_one() {
    let small = storage_draw_seconds(64 << 10);
    let large = storage_draw_seconds(48 << 20);
    assert!(large < small * 8.0 + 2e-4, "a draw with a 48 MB storage buffer took {:.1} us, with a 64 KB one {:.1} us", large * 1e6, small * 1e6);
}

const GAME_VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nlayout(location = 0) uniform vec4 u;\nout vec2 uv;\nvoid main() { uv = pos.xy + u.xy; gl_Position = pos; }\n";

/// A game's draw: a texture bind, a uniform and `glDrawRangeElements` from the vertex array's element buffer, per
/// iteration (the figure is per draw, its binds included). `compat`: a compatibility profile context (the games'
/// contexts).
fn game_like(name: &str, compat: bool, templates: bool) {
    use crate::textures::{ParamVariant, TexRef};
    let (mut c, a) = crate::context::test_context_with(|at| {
        if compat {
            at.profile = crate::context::Profile::Compatibility;
        }
    });
    let p = program(&mut c, GAME_VS, TEX_FS);
    c.use_program(p).unwrap();
    let loc = c.get_uniform_location(p, "u").unwrap();
    let b = c.create_buffers(2).unwrap();
    c.buffer_data(BufRef::Named(b[0]), 4 * 16, Some(&[0u8; 64]), GL_STATIC_DRAW).unwrap();
    let idx: Vec<u8> = [0u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
    c.buffer_data(BufRef::Named(b[1]), idx.len() as i64, Some(&idx), GL_STATIC_DRAW).unwrap();
    let vao = c.create_vertex_arrays(1).unwrap()[0];
    c.vertex_array_vertex_buffer(vao, 0, b[0], 0, 16).unwrap();
    c.vertex_array_attrib_format(vao, 0, 4, GL_FLOAT, false, 0, false, false).unwrap();
    c.vertex_array_attrib_binding(vao, 0, 0).unwrap();
    c.enable_vertex_array_attrib(vao, 0, true).unwrap();
    c.vertex_array_element_buffer(vao, b[1]).unwrap();
    c.bind_vertex_array(vao).unwrap();
    let ts = c.gen_textures(2).unwrap();
    for &t in &ts {
        c.bind_texture(GL_TEXTURE_2D, t).unwrap();
        c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, GL_RGBA8, 4, 4, 1).unwrap();
        c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_MIN_FILTER, &[GL_LINEAR as f64], ParamVariant::I).unwrap();
    }
    if templates {
        c.enable_draw_templates();
    }
    bench(name, 1, &mut c, &a, |c, i| {
        let v = [i as f32 * 1e-6, 0.0, 0.0, 0.0];
        if templates {
            api_call_template_safe(c, false, |c| c.bind_texture(GL_TEXTURE_2D, ts[i % 2]));
            api_call_template_safe(c, true, |c| c.uniform(loc, 1, UniformValues::F32(&v), 4, "glUniform4fv"));
            api_call_template_safe(c, true, |c| c.draw_range_elements("glDrawRangeElements", GL_TRIANGLES, 0, 3, 6, GL_UNSIGNED_SHORT, Indices::Offset(0), 0));
        } else {
            api_call(c, false, |c| c.bind_texture(GL_TEXTURE_2D, ts[i % 2]));
            api_call(c, true, |c| c.uniform(loc, 1, UniformValues::F32(&v), 4, "glUniform4fv"));
            api_call(c, false, |c| c.draw_range_elements("glDrawRangeElements", GL_TRIANGLES, 0, 3, 6, GL_UNSIGNED_SHORT, Indices::Offset(0), 0));
        }
    });
}

#[test]
#[ignore]
fn callbench_game_core() {
    game_like("game_core", false, false);
    game_like("game_core_templates", false, true);
}

/// The game-like frame with draw templates alone (as the GL API dispatcher runs it).
#[test]
#[ignore]
fn callbench_game_core_tpl() {
    game_like("game_core_templates", false, true);
}

#[test]
#[ignore]
fn callbench_game_compat_tpl() {
    game_like("game_compat_templates", true, true);
}

#[test]
#[ignore]
fn callbench_game_compat() {
    game_like("game_compat", true, false);
    game_like("game_compat_templates", true, true);
}

/// The commands of `c`'s submitted command lists since the last call.
fn commands_since(c: &mut Context, a: &gpu::testing::NullAdapter) -> Vec<gpu::Command> {
    c.submit();
    let cmds = a.submitted().into_iter().flat_map(|l| l.commands).collect();
    a.clear_submitted();
    cmds
}

/// A context of [`game_like`]'s setup with draw templates on: the program (a sampler and a uniform), the textures.
fn template_setup() -> (Context, Arc<gpu::testing::NullAdapter>, u32, Vec<u32>, i32) {
    use crate::textures::{ParamVariant, TexRef};
    let (mut c, a) = test_context();
    let p = program(&mut c, GAME_VS, TEX_FS);
    c.use_program(p).unwrap();
    let loc = c.get_uniform_location(p, "u").unwrap();
    let b = c.create_buffers(2).unwrap();
    c.buffer_data(BufRef::Named(b[0]), 4 * 16, Some(&[0u8; 64]), GL_STATIC_DRAW).unwrap();
    let idx: Vec<u8> = [0u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect();
    c.buffer_data(BufRef::Named(b[1]), idx.len() as i64, Some(&idx), GL_STATIC_DRAW).unwrap();
    let vao = c.create_vertex_arrays(1).unwrap()[0];
    c.vertex_array_vertex_buffer(vao, 0, b[0], 0, 16).unwrap();
    c.vertex_array_attrib_format(vao, 0, 4, GL_FLOAT, false, 0, false, false).unwrap();
    c.vertex_array_attrib_binding(vao, 0, 0).unwrap();
    c.enable_vertex_array_attrib(vao, 0, true).unwrap();
    c.vertex_array_element_buffer(vao, b[1]).unwrap();
    c.bind_vertex_array(vao).unwrap();
    let ts = c.gen_textures(2).unwrap();
    for &t in &ts {
        c.bind_texture(GL_TEXTURE_2D, t).unwrap();
        c.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, GL_RGBA8, 4, 4, 1).unwrap();
        c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_MIN_FILTER, &[GL_LINEAR as f64], ParamVariant::I).unwrap();
    }
    c.enable_draw_templates();
    (c, a, b[0], ts, loc)
}

fn template_draw(c: &mut Context, tex: u32) {
    api_call_template_safe(c, false, |c| c.bind_texture(GL_TEXTURE_2D, tex));
    api_call_template_safe(c, true, |c| c.draw_range_elements("glDrawRangeElements", GL_TRIANGLES, 0, 3, 6, GL_UNSIGNED_SHORT, Indices::Offset(0), 0));
}

fn bind_groups_of(cmds: &[gpu::Command], index: u32) -> Vec<gpu::BindGroupId> {
    cmds.iter()
        .filter_map(|c| match c {
            gpu::Command::SetBindGroup { index: i, group, .. } if *i == index => Some(*group),
            _ => None,
        })
        .collect()
}

#[test]
fn a_template_replays_the_bindings_of_its_textures() {
    let (mut c, a, _, ts, _) = template_setup();
    template_draw(&mut c, ts[0]);
    template_draw(&mut c, ts[1]);
    assert_eq!(c.draw.templates.len(), 2);
    template_draw(&mut c, ts[0]);
    template_draw(&mut c, ts[1]);
    assert_eq!(c.draw.templates.len(), 2, "the second round is replayed");
    let groups = bind_groups_of(&commands_since(&mut c, &a), 1);
    assert_eq!(groups.len(), 4);
    assert_ne!(groups[0], groups[1]);
    assert_eq!(groups[0], groups[2]);
    assert_eq!(groups[1], groups[3]);
}

/// A command the dispatcher classifies key-neutral (draws, non-sampler uniform setters).
fn api_call_key_neutral(c: &mut Context, call: impl FnOnce(&mut Context) -> crate::GlResult<()>) {
    c.begin_gl_command_keyed(true, false, true, true);
    let result = call(c);
    c.record(result.clone());
    c.end_gl_command();
    result.unwrap();
}

#[test]
fn a_draw_after_key_neutral_commands_reuses_the_key_and_a_bind_does_not() {
    let (mut c, _a, _, ts, loc) = template_setup();
    let draw = |c: &mut Context| {
        api_call_key_neutral(c, |c| c.draw_range_elements("glDrawRangeElements", GL_TRIANGLES, 0, 3, 6, GL_UNSIGNED_SHORT, Indices::Offset(0), 0));
    };
    let slot = |c: &Context| c.draw.key_slot.map(|(s, _)| s);
    template_draw(&mut c, ts[0]);
    template_draw(&mut c, ts[0]);
    let s0 = slot(&c);
    template_draw(&mut c, ts[1]);
    template_draw(&mut c, ts[1]);
    let s1 = slot(&c);
    assert!(s0.is_some() && s1.is_some() && s0 != s1);
    // Uniforms and draws only: the last key (texture 1) is reused, with its template.
    api_call_key_neutral(&mut c, |c| c.uniform(loc, 1, crate::programs::uniforms::UniformValues::F32(&[1.0, 0.0, 0.0, 0.0]), 4, "glUniform4f"));
    draw(&mut c);
    assert!(c.draw.key_reused, "the key of the last draw is reused");
    assert_eq!(slot(&c), s1);
    // A bind in between: the key is built again and finds the template of texture 0.
    template_draw(&mut c, ts[0]);
    assert!(!c.draw.key_reused);
    assert_eq!(slot(&c), s0);
    draw(&mut c);
    assert!(c.draw.key_reused);
    assert_eq!(slot(&c), s0);
    assert_eq!(c.draw.templates.len(), 2, "no new templates");
}

#[test]
fn a_state_command_retires_the_templates() {
    let (mut c, a, _, ts, _) = template_setup();
    template_draw(&mut c, ts[0]);
    template_draw(&mut c, ts[0]);
    api_call(&mut c, false, |c| c.enable(GL_BLEND));
    template_draw(&mut c, ts[0]);
    let pipelines: Vec<_> = commands_since(&mut c, &a)
        .iter()
        .filter_map(|c| match c {
            gpu::Command::SetRenderPipeline(p) => Some(*p),
            _ => None,
        })
        .collect();
    assert_ne!(pipelines.first(), pipelines.last(), "blending makes another pipeline");
}

#[test]
fn a_replayed_template_draws_with_the_current_uniforms() {
    let (mut c, a, _, ts, loc) = template_setup();
    c.draw.draw_records = false;
    template_draw(&mut c, ts[0]);
    template_draw(&mut c, ts[1]);
    let _ = commands_since(&mut c, &a);
    // Two replays in one submission, each after a new value: two slots of the default block.
    api_call_template_safe(&mut c, true, |c| c.uniform(loc, 1, UniformValues::F32(&[1.0, 2.0, 3.0, 4.0]), 4, "glUniform4fv"));
    template_draw(&mut c, ts[0]);
    api_call_template_safe(&mut c, true, |c| c.uniform(loc, 1, UniformValues::F32(&[5.0, 6.0, 7.0, 8.0]), 4, "glUniform4fv"));
    template_draw(&mut c, ts[0]);
    let offsets: Vec<Vec<u32>> = commands_since(&mut c, &a)
        .iter()
        .filter_map(|c| match c {
            gpu::Command::SetBindGroup { index: 0, dynamic_offsets, .. } => Some(dynamic_offsets.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(offsets.len(), 2, "{offsets:?}");
    assert_ne!(offsets[0], offsets[1]);
}

#[test]
fn a_replay_binds_the_new_store_of_a_vertex_buffer() {
    let (mut c, a, vb, ts, _) = template_setup();
    template_draw(&mut c, ts[0]);
    template_draw(&mut c, ts[0]);
    let before: Vec<_> = commands_since(&mut c, &a)
        .iter()
        .filter_map(|c| match c {
            gpu::Command::SetVertexBuffer { buffer, .. } => Some(*buffer),
            _ => None,
        })
        .collect();
    api_call(&mut c, false, |c| c.buffer_data(BufRef::Named(vb), 64, Some(&[1; 64]), GL_STATIC_DRAW));
    template_draw(&mut c, ts[0]);
    let after: Vec<_> = commands_since(&mut c, &a)
        .iter()
        .filter_map(|c| match c {
            gpu::Command::SetVertexBuffer { buffer, .. } => Some(*buffer),
            _ => None,
        })
        .collect();
    assert_eq!(after.len(), 1);
    assert_ne!(before.first(), after.first());
}

#[test]
fn templates_follow_state_toggles() {
    let (mut c, a, _, ts, _) = template_setup();
    let state = |c: &mut Context, on: bool| {
        c.begin_gl_command_state(false, true);
        let r = if on { c.enable(GL_BLEND) } else { c.disable(GL_BLEND) };
        c.record(r.clone());
        c.end_gl_command();
        r.unwrap();
    };
    for _ in 0..2 {
        state(&mut c, false);
        template_draw(&mut c, ts[0]);
        state(&mut c, true);
        template_draw(&mut c, ts[0]);
    }
    assert_eq!(c.draw.templates.len(), 2, "one template per state, the second round replays them");
    let pipelines: Vec<_> = commands_since(&mut c, &a)
        .iter()
        .filter_map(|c| match c {
            gpu::Command::SetRenderPipeline(p) => Some(*p),
            _ => None,
        })
        .collect();
    assert_eq!(pipelines.len(), 4);
    assert_ne!(pipelines[0], pipelines[1]);
    assert_eq!((pipelines[0], pipelines[1]), (pipelines[2], pipelines[3]));
}

#[test]
fn a_replay_follows_the_vertex_binding_offset() {
    let (mut c, a, vb, ts, _) = template_setup();
    let vao = c.vertex.bound;
    template_draw(&mut c, ts[0]);
    template_draw(&mut c, ts[0]);
    let _ = commands_since(&mut c, &a);
    api_call_template_safe(&mut c, false, |c| c.vertex_array_vertex_buffer(vao, 0, vb, 16, 16));
    template_draw(&mut c, ts[0]);
    api_call_template_safe(&mut c, false, |c| c.vertex_array_vertex_buffer(vao, 0, vb, 0, 16));
    template_draw(&mut c, ts[0]);
    let offsets: Vec<u64> = commands_since(&mut c, &a)
        .iter()
        .filter_map(|c| match c {
            gpu::Command::SetVertexBuffer { offset, .. } => Some(*offset),
            _ => None,
        })
        .collect();
    assert_eq!(offsets, vec![16, 0]);
    assert!(c.draw.templates.len() <= 2, "the offset moves the template, it makes no new one");
}

#[test]
fn a_replay_uploads_the_current_attribute_values() {
    let (mut c, a, _, ts, _) = template_setup();
    let vao = c.vertex.bound;
    api_call(&mut c, false, |c| c.enable_vertex_array_attrib(vao, 0, false));
    template_draw(&mut c, ts[0]);
    template_draw(&mut c, ts[0]);
    let _ = commands_since(&mut c, &a);
    api_call_template_safe(&mut c, false, |c| c.set_attrib_float(0, &[1.0, 2.0, 3.0, 4.0], 4));
    template_draw(&mut c, ts[0]);
    api_call_template_safe(&mut c, false, |c| c.set_attrib_float(0, &[5.0, 6.0, 7.0, 8.0], 4));
    template_draw(&mut c, ts[0]);
    let cmds = commands_since(&mut c, &a);
    let offsets: Vec<u64> = cmds
        .iter()
        .filter_map(|c| match c {
            gpu::Command::SetVertexBuffer { offset, .. } => Some(*offset),
            _ => None,
        })
        .collect();
    assert_eq!(offsets.len(), 2, "{offsets:?}");
    assert_ne!(offsets[0], offsets[1], "each replay uploads the values of now");
}

#[test]
fn a_replay_binds_uniform_ranges_at_their_offsets_of_now() {
    let (mut c, a) = test_context();
    let p = program(&mut c, UBO_VS, FS);
    c.use_program(p).unwrap();
    let b = c.create_buffers(2).unwrap();
    c.buffer_data(BufRef::Named(b[0]), 48, Some(&[0u8; 48]), GL_STATIC_DRAW).unwrap();
    c.buffer_data(BufRef::Named(b[1]), 1024, Some(&[0u8; 1024]), GL_DYNAMIC_DRAW).unwrap();
    let vao = c.create_vertex_arrays(1).unwrap()[0];
    c.vertex_array_vertex_buffer(vao, 0, b[0], 0, 16).unwrap();
    c.vertex_array_attrib_format(vao, 0, 4, GL_FLOAT, false, 0, false, false).unwrap();
    c.vertex_array_attrib_binding(vao, 0, 0).unwrap();
    c.enable_vertex_array_attrib(vao, 0, true).unwrap();
    c.bind_vertex_array(vao).unwrap();
    c.enable_draw_templates();
    let draw_at = |c: &mut Context, off: i64| {
        api_call_template_safe(c, false, |c| c.bind_buffer_range(GL_UNIFORM_BUFFER, 1, b[1], off, 64));
        api_call_template_safe(c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3));
    };
    draw_at(&mut c, 0);
    draw_at(&mut c, 0);
    let _ = commands_since(&mut c, &a);
    draw_at(&mut c, 256);
    draw_at(&mut c, 512);
    let offsets: Vec<Vec<u32>> = commands_since(&mut c, &a)
        .iter()
        .filter_map(|c| match c {
            gpu::Command::SetBindGroup { index: 0, dynamic_offsets, .. } => Some(dynamic_offsets.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(offsets.len(), 2, "{offsets:?}");
    assert!(offsets[0].contains(&256) && offsets[1].contains(&512), "{offsets:?}");
    assert_eq!(c.draw.templates.len(), 1, "the ring offsets share one template");
}

#[test]
fn a_texture_parameter_keys_the_templates_of_its_texture() {
    use crate::textures::{ParamVariant, TexRef};
    let (mut c, a, _, ts, _) = template_setup();
    template_draw(&mut c, ts[0]);
    template_draw(&mut c, ts[0]);
    let gen = c.draw.state_gen;
    api_call_template_safe(&mut c, false, |c| c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_MIN_FILTER, &[GL_LINEAR as f64], ParamVariant::I));
    assert_eq!(c.draw.state_gen, gen, "setting the value it has changes nothing");
    let _ = commands_since(&mut c, &a);
    template_draw(&mut c, ts[0]);
    let n = c.draw.templates.len();
    // Sampler state of a texture whose values are numbered: the templates stay, the key tells the values apart.
    api_call_template_safe(&mut c, false, |c| c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_MIN_FILTER, &[GL_NEAREST as f64], ParamVariant::I));
    assert_eq!(c.draw.state_gen, gen);
    template_draw(&mut c, ts[0]);
    assert_eq!(c.draw.templates.len(), n + 1, "a template of the new values");
    api_call_template_safe(&mut c, false, |c| c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_MIN_FILTER, &[GL_LINEAR as f64], ParamVariant::I));
    template_draw(&mut c, ts[0]);
    assert_eq!(c.draw.templates.len(), n + 1, "the template of the first values is replayed");
    let groups = bind_groups_of(&commands_since(&mut c, &a), 1);
    assert_eq!(groups.len(), 3, "{groups:?}");
    assert_ne!(groups[0], groups[1], "the new filter is another sampler");
    assert_eq!(groups[0], groups[2]);
    // The levels (they also decide what an attachment of the texture is) retire every template.
    api_call_template_safe(&mut c, false, |c| c.tex_parameter(TexRef::Bound(GL_TEXTURE_2D), GL_TEXTURE_MAX_LEVEL, &[0.0], ParamVariant::I));
    assert_ne!(c.draw.state_gen, gen);
}

/// The templates of a draw into the default framebuffer outlive a present that keeps its buffers.
#[test]
fn a_present_keeps_the_templates_of_the_default_framebuffer() {
    let (mut c, _a, _, ts, _) = template_setup();
    template_draw(&mut c, ts[0]);
    let n = c.draw.templates.len();
    c.after_present();
    template_draw(&mut c, ts[0]);
    assert_eq!(c.draw.templates.len(), n, "replayed after the present");
}

#[test]
fn a_command_of_another_context_of_the_group_retires_the_templates() {
    use crate::textures::TexRef;
    let (mut c, a, _, ts, _) = template_setup();
    let mut other = Context::new(a.clone(), &crate::ContextAttribs::default(), Some(c.share_group().clone()));
    template_draw(&mut c, ts[0]);
    template_draw(&mut c, ts[0]);
    let before = c.draw.templates.len();
    let gen = c.share.template_gen();
    // A texture of the group gets new storage in the other context: the first context's draw is prepared again.
    other.begin_gl_command(false);
    other.bind_texture(GL_TEXTURE_2D, ts[0]).unwrap();
    let r = other.tex_storage(2, TexRef::Bound(GL_TEXTURE_2D), 1, GL_RGBA8, 8, 8, 1);
    other.record(r);
    other.end_gl_command();
    assert_ne!(c.share.template_gen(), gen);
    template_draw(&mut c, ts[0]);
    assert_eq!(c.draw.templates.len(), before + 1, "a new template under the new generation");
}

/// Template replays with per-draw records: each new value is another record of the bound window (another first instance),
/// with no new offset for the vertex group.
#[test]
fn a_replayed_template_draws_with_the_record_of_the_current_uniforms() {
    let (mut c, a, _, ts, loc) = template_setup();
    c.draw.draw_records = true;
    template_draw(&mut c, ts[0]);
    template_draw(&mut c, ts[1]);
    let _ = commands_since(&mut c, &a);
    api_call_template_safe(&mut c, true, |c| c.uniform(loc, 1, UniformValues::F32(&[1.0, 2.0, 3.0, 4.0]), 4, "glUniform4fv"));
    template_draw(&mut c, ts[0]);
    api_call_template_safe(&mut c, true, |c| c.uniform(loc, 1, UniformValues::F32(&[5.0, 6.0, 7.0, 8.0]), 4, "glUniform4fv"));
    template_draw(&mut c, ts[0]);
    let cmds = commands_since(&mut c, &a);
    let firsts: Vec<u32> = cmds
        .iter()
        .filter_map(|c| match c {
            gpu::Command::Draw { first_instance, .. } | gpu::Command::DrawIndexed { first_instance, .. } => Some(*first_instance),
            _ => None,
        })
        .collect();
    assert_eq!(firsts.len(), 2, "{cmds:?}");
    assert_ne!(firsts[0], firsts[1]);
    let offsets: Vec<Vec<u32>> = cmds
        .iter()
        .filter_map(|c| match c {
            gpu::Command::SetBindGroup { index: 0, dynamic_offsets, .. } => Some(dynamic_offsets.clone()),
            _ => None,
        })
        .collect();
    assert!(offsets.len() <= 1, "{offsets:?}");
}

/// A draw from a client-side array (compatibility profile, vertex array 0) replays the template of the compatibility
/// layer's nested draw: each replay uploads the array's contents of now.
#[test]
fn a_client_array_draw_replays_its_template_with_the_data_of_now() {
    let (mut c, a) = crate::context::test_context_with(|at| at.profile = crate::context::Profile::Compatibility);
    let p = program(&mut c, GAME_VS, TEX_FS);
    c.use_program(p).unwrap();
    c.enable_draw_templates();
    let mut data = [0f32; 16];
    let draw = |c: &mut Context, data: &[f32; 16]| {
        api_call_template_safe(c, false, |c| c.vertex_attrib_pointer(0, 4, GL_FLOAT, false, 16, data.as_ptr() as usize, false, false));
        api_call_template_safe(c, false, |c| c.enable_vertex_attrib_array(0, true));
        api_call_template_safe(c, true, |c| c.draw_arrays(GL_TRIANGLES, 0, 3));
    };
    draw(&mut c, &data);
    let n = c.draw.templates.len();
    assert!(n >= 1, "the nested draw made a template");
    let _ = commands_since(&mut c, &a);
    data[0] = 0.5;
    draw(&mut c, &data);
    draw(&mut c, &data);
    assert_eq!(c.draw.templates.len(), n, "replayed");
    let cmds = commands_since(&mut c, &a);
    let draws = cmds.iter().filter(|x| matches!(x, gpu::Command::Draw { .. })).count();
    assert_eq!(draws, 2, "{cmds:?}");
    let slots: Vec<u64> = cmds.iter().filter_map(|x| match x { gpu::Command::SetVertexBuffer { slot: 0, offset, .. } => Some(*offset), _ => None }).collect();
    assert_eq!(slots.len(), 2, "each replay binds its own upload: {cmds:?}");
    assert_ne!(slots[0], slots[1]);
}
