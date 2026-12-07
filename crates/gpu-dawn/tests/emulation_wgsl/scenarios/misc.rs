//! Texture views across formats, compatibility quads / polygons / borders, sparse textures, mesh shaders, compute
//! with images and atomics.

use std::ffi::c_void;

use gl_api::imp::*;
use gl_core::enums::*;
use gl_core::types::GLenum;

use crate::harness::*;

pub fn scenarios() -> Vec<Scenario> {
    let mut v = vec![
        sc!("alias/texture_view_r32ui_of_rgba8_sampled", Api::Core, [], |s| alias(s, false)),
        sc!("alias/texture_view_r32ui_of_rgba8_image", Api::Core, [], |s| alias(s, true)),
        sc!("sparse/commit_and_sample", Api::Core, [], |s| sparse(s)),
        sc!("mesh/mesh_only", Api::Core, [], |s| mesh(s, false)),
        sc!("mesh/task_and_mesh", Api::Core, [], |s| mesh(s, true)),
        sc!("compat/border_texels_clamp", Api::Compat, [], |s| border(s)),
        sc!("compute/image_atomics_and_barrier", Api::Core, [], |s| compute_images(s)),
        sc!("depth_clamp/fragment_shader", Api::Core, ["0.46875f"], |s| depth_clamp(s, Clamp::Fragment)),
        sc!("depth_clamp/fragment_depth_written", Api::Core, ["0.46875f"], |s| depth_clamp(s, Clamp::DepthWritten)),
        sc!("depth_clamp/no_fragment_shader", Api::Core, ["0.46875f", "@builtin(frag_depth)"], |s| depth_clamp(s, Clamp::VertexOnly)),
        sc!("depth_clamp/early_fragment_tests", Api::Core, ["0.46875f"], |s| depth_clamp(s, Clamp::EarlyTests)),
    ];
    for (name, mode) in [("quads", GL_QUADS), ("quad_strip", GL_QUAD_STRIP), ("polygon", GL_POLYGON)] {
        for (pm, pmode) in [("fill", GL_FILL), ("line", GL_LINE), ("point", GL_POINT)] {
            v.push(scn(format!("compat/{name}/{pm}"), Api::Compat, &[], move |s| quads(s, mode, pmode)));
        }
    }
    v
}

fn fullscreen(s: &mut Sc) {
    s.vao();
    s.attrib_f32(0, 4, &[-1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0]);
}

fn alias(s: &mut Sc, image: bool) {
    s.step("setup");
    let orig = s.tex2d(GL_RGBA8, 16, 16);
    let mut view = 0;
    // SAFETY: valid out pointer.
    unsafe { glGenTextures(&mut s.c, 1, &mut view) };
    glTextureView(&mut s.c, view, GL_TEXTURE_2D, orig, GL_R32UI, 0, 1, 0, 1);
    s.check_gl();
    let fs = if image {
        "#version 450\nlayout(r32ui, binding = 0) uniform uimage2D img;\nlayout(location = 0) out vec4 c;\nvoid main() { uint v = imageLoad(img, ivec2(gl_FragCoord.xy) % 16).x; imageStore(img, ivec2(gl_FragCoord.xy) % 16, uvec4(v + 1u)); c = vec4(float(v)); }\n"
    } else {
        "#version 450\nlayout(binding = 0) uniform usampler2D tex;\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(float(texelFetch(tex, ivec2(gl_FragCoord.xy) % 16, 0).x)); }\n"
    };
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, fs)]);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    if image {
        glBindImageTexture(&mut s.c, 0, view, 0, 0, 0, GL_READ_WRITE, GL_R32UI);
    } else {
        glActiveTexture(&mut s.c, GL_TEXTURE0);
        glBindTexture(&mut s.c, GL_TEXTURE_2D, view);
        glTexParameteri(&mut s.c, GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as i32);
        glTexParameteri(&mut s.c, GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as i32);
    }
    // Write through the original, read through the view, write through the view and read the original.
    let t = s.tex2d(GL_RGBA8, 32, 32);
    s.fbo_color(t);
    glViewport(&mut s.c, 0, 0, 32, 32);
    s.step("draw reading the view");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
    s.step("draw reading the original after the view");
    let fs2 = "#version 450\nlayout(binding = 0) uniform sampler2D tex;\nlayout(location = 0) out vec4 c;\nvoid main() { c = texelFetch(tex, ivec2(gl_FragCoord.xy) % 16, 0); }\n";
    let p2 = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, fs2)]);
    glUseProgram(&mut s.c, p2);
    glActiveTexture(&mut s.c, GL_TEXTURE0);
    glBindTexture(&mut s.c, GL_TEXTURE_2D, orig);
    glTexParameteri(&mut s.c, GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as i32);
    glTexParameteri(&mut s.c, GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as i32);
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
}

fn sparse(s: &mut Sc) {
    s.step("setup");
    let mut t = 0;
    // SAFETY: valid out pointer.
    unsafe { glGenTextures(&mut s.c, 1, &mut t) };
    glBindTexture(&mut s.c, GL_TEXTURE_2D, t);
    glTexParameteri(&mut s.c, GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, 1);
    glTexStorage2D(&mut s.c, GL_TEXTURE_2D, 1, GL_RGBA8, 256, 256);
    s.check_gl();
    glTexPageCommitmentARB(&mut s.c, GL_TEXTURE_2D, 0, 0, 0, 0, 128, 128, 1, 1);
    s.check_gl();
    glTexParameteri(&mut s.c, GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST as i32);
    glTexParameteri(&mut s.c, GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST as i32);
    let fs = "#version 450\n#extension GL_ARB_sparse_texture2 : require\n#extension GL_ARB_sparse_texture_clamp : require\nlayout(binding = 0) uniform sampler2D tex;\nlayout(location = 0) out vec4 c;\n\
void main() { vec4 v = vec4(0.0); int code = sparseTextureARB(tex, gl_FragCoord.xy / 64.0, v); c = sparseTexelsResidentARB(code) ? v : vec4(1.0, 0.0, 1.0, 1.0); }\n";
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, fs)]);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
    // Sparse images.
    let cs = "#version 450\nlayout(local_size_x = 4, local_size_y = 4) in;\nlayout(rgba8, binding = 0) writeonly uniform image2D img;\nvoid main() { imageStore(img, ivec2(gl_GlobalInvocationID.xy) * 16, vec4(1.0)); }\n";
    let cp = s.program(&[(GL_COMPUTE_SHADER, cs)]);
    glUseProgram(&mut s.c, cp);
    glBindImageTexture(&mut s.c, 0, t, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
    s.step("image stores into a sparse texture");
    glDispatchCompute(&mut s.c, 4, 4, 1);
}

fn mesh(s: &mut Sc, with_task: bool) {
    s.step("setup");
    let mesh = if with_task {
        "#version 450\n#extension GL_EXT_mesh_shader : require\nlayout(local_size_x = 4) in;\nlayout(triangles, max_vertices = 3, max_primitives = 1) out;\ntaskPayloadSharedEXT vec4 pay;\nlayout(location = 0) out vec4 color[];\n\
void main() {\n  SetMeshOutputsEXT(3, 1);\n  gl_MeshVerticesEXT[gl_LocalInvocationIndex].gl_Position = vec4(0.0);\n  color[gl_LocalInvocationIndex] = pay;\n  gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);\n}\n"
    } else {
        "#version 450\n#extension GL_EXT_mesh_shader : require\nlayout(local_size_x = 4) in;\nlayout(triangles, max_vertices = 3, max_primitives = 1) out;\nlayout(location = 0) out vec4 color[];\n\
void main() {\n  SetMeshOutputsEXT(3, 1);\n  gl_MeshVerticesEXT[gl_LocalInvocationIndex].gl_Position = vec4(0.0);\n  color[gl_LocalInvocationIndex] = vec4(1.0);\n  gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);\n}\n"
    };
    let task = "#version 450\n#extension GL_EXT_mesh_shader : require\nlayout(local_size_x = 1) in;\ntaskPayloadSharedEXT vec4 pay;\nvoid main() { pay = vec4(1.0, 0.5, 0.25, 1.0); EmitMeshTasksEXT(2, 1, 1); }\n";
    let fs = "#version 450\nlayout(location = 0) in vec4 color;\nlayout(location = 0) out vec4 c;\nvoid main() { c = color; }\n";
    let mut stages: Vec<(GLenum, &str)> = vec![(GL_MESH_SHADER_EXT, mesh), (GL_FRAGMENT_SHADER, fs)];
    if with_task {
        stages.insert(0, (GL_TASK_SHADER_EXT, task));
    }
    let p = s.program(&stages);
    glUseProgram(&mut s.c, p);
    s.step("draw mesh tasks");
    glDrawMeshTasksEXT(&mut s.c, 2, 1, 1);
}

fn border(s: &mut Sc) {
    s.step("setup");
    let mut t = 0;
    // SAFETY: valid out pointer.
    unsafe { glGenTextures(&mut s.c, 1, &mut t) };
    glBindTexture(&mut s.c, GL_TEXTURE_2D, t);
    let texels = vec![200u8; 6 * 6 * 4];
    // A 4x4 image with a border of 1 texel.
    // SAFETY: `texels` holds (4 + 2)^2 RGBA texels.
    unsafe { glTexImage2D(&mut s.c, GL_TEXTURE_2D, 0, GL_RGBA8 as i32, 4, 4, 1, GL_RGBA, GL_UNSIGNED_BYTE, texels.as_ptr().cast::<c_void>()) };
    glTexParameteri(&mut s.c, GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR as i32);
    glTexParameteri(&mut s.c, GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR as i32);
    glTexParameteri(&mut s.c, GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP as i32);
    glTexParameteri(&mut s.c, GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER as i32);
    let fs = "#version 450 compatibility\nlayout(binding = 0) uniform sampler2D tex;\nlayout(location = 0) out vec4 c;\nvoid main() { c = texture(tex, gl_FragCoord.xy / 16.0 - 0.5); }\n";
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, fs)]);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
}

fn quads(s: &mut Sc, mode: GLenum, polygon_mode: GLenum) {
    s.step("setup");
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, FS_RED)]);
    glUseProgram(&mut s.c, p);
    s.vao();
    s.attrib_f32(0, 4, &ring(8));
    glPolygonMode(&mut s.c, GL_FRONT_AND_BACK, polygon_mode);
    s.step("draw arrays");
    glDrawArrays(&mut s.c, mode, 0, 8);
    s.step("draw indirect (GPU rewrite)");
    let cmd: Vec<u8> = [8u32, 1, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
    s.buffer(GL_DRAW_INDIRECT_BUFFER, &cmd);
    // SAFETY: with a draw indirect buffer bound the pointer is an offset.
    unsafe { glDrawArraysIndirect(&mut s.c, mode, std::ptr::null()) };
}

fn compute_images(s: &mut Sc) {
    s.step("setup");
    let cs = "#version 450\nlayout(local_size_x = 8, local_size_y = 8) in;\nlayout(r32ui, binding = 0) coherent uniform uimage2D img;\nlayout(std430, binding = 0) buffer B { uint n; } b;\n\
shared uint tmp[64];\nvoid main() { tmp[gl_LocalInvocationIndex] = gl_LocalInvocationIndex; barrier(); imageAtomicAdd(img, ivec2(gl_GlobalInvocationID.xy), tmp[(gl_LocalInvocationIndex + 1u) % 64u]); atomicAdd(b.n, 1u); memoryBarrierShared(); }\n";
    let p = s.program(&[(GL_COMPUTE_SHADER, cs)]);
    glUseProgram(&mut s.c, p);
    let t = s.tex2d(GL_R32UI, 16, 16);
    glBindImageTexture(&mut s.c, 0, t, 0, 0, 0, GL_READ_WRITE, GL_R32UI);
    let b = s.buffer_empty(GL_SHADER_STORAGE_BUFFER, 16);
    glBindBufferBase(&mut s.c, GL_SHADER_STORAGE_BUFFER, 0, b);
    s.step("dispatch");
    glDispatchCompute(&mut s.c, 2, 2, 1);
    glMemoryBarrier(&mut s.c, GL_ALL_BARRIER_BITS);
}

#[derive(Clone, Copy)]
enum Clamp {
    /// A fragment shader reading `gl_FragCoord.z`.
    Fragment,
    /// A fragment shader writing `gl_FragDepth`.
    DepthWritten,
    /// A program without a fragment shader (depth-only draw).
    VertexOnly,
    /// `early_fragment_tests` with an image store (the marker pass of the early tests emulation).
    EarlyTests,
}

/// GL_DEPTH_CLAMP on a device without depth clip control: the vertex stage compresses the clip depth and the fragment
/// stage restores and clamps it. Skipped on devices that have the feature (TWILIGHT_DISABLE_FEATURES=depth-clip-control
/// switches it off in the device the test creates).
fn depth_clamp(s: &mut Sc, kind: Clamp) {
    use gpu::GraphicsAdapter;
    if s.rec.features().has(gpu::Feature::DepthClipControl) {
        s.skip("the device has depth-clip-control, so GL_DEPTH_CLAMP is native (TWILIGHT_DISABLE_FEATURES=depth-clip-control switches it off)");
        return;
    }
    s.step("setup");
    const VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nvoid main() { gl_Position = vec4(pos.xy, 2.0, 1.0); }\n";
    let fs = match kind {
        Clamp::Fragment => Some("#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(gl_FragCoord.z, 0.0, 0.0, 1.0); }\n"),
        Clamp::DepthWritten => Some("#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(gl_FragCoord.z, 0.0, 0.0, 1.0); gl_FragDepth = gl_FragCoord.z; }\n"),
        Clamp::EarlyTests => Some("#version 450\nlayout(early_fragment_tests) in;\nlayout(rgba8, binding = 1) writeonly uniform image2D img;\nlayout(location = 0) out vec4 c;\nvoid main() { imageStore(img, ivec2(gl_FragCoord.xy), vec4(1.0)); c = vec4(1.0); }\n"),
        Clamp::VertexOnly => None,
    };
    let p = match fs {
        Some(fs) => s.program(&[(GL_VERTEX_SHADER, VS), (GL_FRAGMENT_SHADER, fs)]),
        None => s.program(&[(GL_VERTEX_SHADER, VS)]),
    };
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    s.target16();
    let mut rb = 0;
    // SAFETY: valid out pointer.
    unsafe { glGenRenderbuffers(&mut s.c, 1, &mut rb) };
    glBindRenderbuffer(&mut s.c, GL_RENDERBUFFER, rb);
    glRenderbufferStorage(&mut s.c, GL_RENDERBUFFER, GL_DEPTH_COMPONENT32F, 16, 16);
    glFramebufferRenderbuffer(&mut s.c, GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb);
    if matches!(kind, Clamp::EarlyTests) {
        let img = s.tex2d(GL_RGBA8, 16, 16);
        glBindImageTexture(&mut s.c, 1, img, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
    }
    if matches!(kind, Clamp::VertexOnly) {
        glColorMask(&mut s.c, 0, 0, 0, 0);
    }
    glClearDepth(&mut s.c, 0.5);
    glClear(&mut s.c, GL_DEPTH_BUFFER_BIT);
    s.en(GL_DEPTH_TEST);
    s.en(GL_DEPTH_CLAMP);
    glDepthRange(&mut s.c, 0.25, 0.75);
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
    s.step("draw with a reversed depth range");
    glDepthRange(&mut s.c, 0.75, 0.25);
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
}
