//! Draw redirects and per-fragment emulations: logic op, advanced blending, framebuffer fetch, fragment shader
//! interlock, image feedback, layered rendering, multiview, multisample emulation, early tests.

use gl_api::imp::*;
use gl_core::enums::*;
use gl_core::types::GLenum;

use crate::harness::*;

pub fn scenarios() -> Vec<Scenario> {
    let mut v = Vec::new();
    // Logic op on every format class, single and multisampled.
    let formats: [(&'static str, GLenum, &'static str); 9] = [
        ("rgba8", GL_RGBA8, "vec4"),
        ("r8", GL_R8, "vec4"),
        ("rg16", GL_RG16, "vec4"),
        ("rgb10_a2", GL_RGB10_A2, "vec4"),
        ("rgba8ui", GL_RGBA8UI, "uvec4"),
        ("rgba8i", GL_RGBA8I, "ivec4"),
        ("rg16ui", GL_RG16UI, "uvec4"),
        ("rgba32ui", GL_RGBA32UI, "uvec4"),
        ("r32i", GL_R32I, "ivec4"),
    ];
    for (name, fmt, ty) in formats {
        for samples in [1, 4] {
            for (opn, op) in [("xor", GL_XOR), ("invert", GL_INVERT), ("and_reverse", GL_AND_REVERSE)] {
                v.push(scn(format!("logicop/{name}/s{samples}/{opn}"), Api::Core, &["textureLoad"], move |s| logic_op(s, fmt, ty, samples, op)));
            }
        }
    }
    // Advanced blend equations.
    for (i, eq) in gl_core::mappings::BLEND_ADVANCED_EQUATIONS.iter().copied().enumerate() {
        for samples in [1, 4] {
            v.push(scn(format!("blend_advanced/{i:02}_0x{eq:x}/s{samples}"), Api::Core, &["unpremultiply"], move |s| advanced_blend(s, eq, samples)));
        }
    }
    v.push(sc!("blend_advanced/rgba16f_dest", Api::Core, ["unpremultiply"], |s| advanced_blend_fmt(s, GL_RGBA16F)));
    // Framebuffer fetch.
    v.push(sc!("fetch/es_color", Api::Es, ["textureLoad"], |s| fb_fetch(s, false)));
    v.push(sc!("fetch/es_color_depth_stencil", Api::Es, ["textureLoad"], |s| fb_fetch(s, true)));
    // Fragment shader interlock and image feedback.
    for ord in ["pixel_interlock_ordered", "pixel_interlock_unordered", "sample_interlock_ordered"] {
        v.push(scn(format!("interlock/{ord}"), Api::Core, &[], move |s| interlock(s, ord)));
    }
    v.push(sc!("images/attachment_feedback", Api::Core, [], |s| image_feedback(s, false)));
    v.push(sc!("images/attachment_feedback_blend", Api::Core, [], |s| image_feedback(s, true)));
    // Layered rendering.
    v.push(sc!("layered/vs_layer_array", Api::Core, [], |s| layered(s, "vs", GL_TEXTURE_2D_ARRAY)));
    v.push(sc!("layered/gs_layer_array", Api::Core, [], |s| layered(s, "gs", GL_TEXTURE_2D_ARRAY)));
    v.push(sc!("layered/gs_layer_3d", Api::Core, [], |s| layered(s, "gs", GL_TEXTURE_3D)));
    v.push(sc!("layered/gs_layer_cube", Api::Core, [], |s| layered(s, "gs", GL_TEXTURE_CUBE_MAP)));
    v.push(sc!("layered/gs_layer_viewport", Api::Core, [], |s| layered(s, "gsvp", GL_TEXTURE_2D_ARRAY)));
    v.push(sc!("multiview/es_two_views", Api::Es, [], |s| multiview(s, 2)));
    v.push(sc!("multiview/es_four_views", Api::Es, [], |s| multiview(s, 4)));
    // Multisample emulation.
    for samples in [2, 4, 8, 16] {
        for variant in ["plain", "sample_shading", "a2c", "a2one", "sample_mask", "sample_id", "ms_texture_fetch", "depth"] {
            v.push(scn(format!("ms/s{samples}/{variant}"), Api::Core, &[], move |s| ms(s, samples, variant)));
        }
    }
    // Early fragment tests.
    v.push(sc!("early_tests/image_write_depth_test", Api::Core, [], |s| early(s, true, true)));
    v.push(sc!("early_tests/image_write_no_early", Api::Core, [], |s| early(s, false, true)));
    v.push(sc!("early_tests/stencil", Api::Core, [], |s| early(s, true, false)));
    v
}

fn fullscreen(s: &mut Sc) {
    s.vao();
    s.attrib_f32(0, 4, &[-1.0, -1.0, 0.0, 1.0, 3.0, -1.0, 0.0, 1.0, -1.0, 3.0, 0.0, 1.0]);
}

/// A 32x32 color target of `fmt` (a texture, or a renderbuffer when multisampled), bound for drawing.
fn target(s: &mut Sc, fmt: GLenum, samples: i32) -> bool {
    if samples > 1 {
        let mut rb = 0;
        // SAFETY: valid out pointer.
        unsafe { glGenRenderbuffers(&mut s.c, 1, &mut rb) };
        glBindRenderbuffer(&mut s.c, GL_RENDERBUFFER, rb);
        glRenderbufferStorageMultisample(&mut s.c, GL_RENDERBUFFER, samples, fmt, 32, 32);
        let mut f = 0;
        // SAFETY: valid out pointer.
        unsafe { glGenFramebuffers(&mut s.c, 1, &mut f) };
        glBindFramebuffer(&mut s.c, GL_FRAMEBUFFER, f);
        glFramebufferRenderbuffer(&mut s.c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    } else {
        let t = s.tex2d(fmt, 32, 32);
        s.fbo_color(t);
    }
    glViewport(&mut s.c, 0, 0, 32, 32);
    let ok = s.framebuffer_complete();
    if !ok {
        s.problem(format!("framebuffer of format 0x{fmt:x} with {samples} samples is incomplete"));
    }
    ok
}

fn logic_op(s: &mut Sc, fmt: GLenum, ty: &str, samples: i32, op: GLenum) {
    s.step("setup");
    let fs = format!("#version 450\nlayout(location = 0) out {ty} c;\nvoid main() {{ c = {ty}(3); }}\n");
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, fs.as_str())]);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    if !target(s, fmt, samples) {
        return;
    }
    s.en(GL_COLOR_LOGIC_OP);
    let r = s.c.logic_op(op);
    s.c.record(r);
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
}

fn advanced_blend_fmt(s: &mut Sc, fmt: GLenum) {
    blend_with(s, GL_MULTIPLY_KHR, fmt, 1);
}

fn advanced_blend(s: &mut Sc, eq: GLenum, samples: i32) {
    blend_with(s, eq, GL_RGBA8, samples);
}

fn blend_with(s: &mut Sc, eq: GLenum, fmt: GLenum, samples: i32) {
    s.step("setup");
    let fs = "#version 450\n#extension GL_KHR_blend_equation_advanced : require\nlayout(blend_support_all_equations) out;\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(0.5, 0.25, 0.75, 0.5); }\n";
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, fs)]);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    if !target(s, fmt, samples) {
        return;
    }
    glClearColor(&mut s.c, 0.2, 0.4, 0.6, 0.8);
    glClear(&mut s.c, GL_COLOR_BUFFER_BIT);
    s.en(GL_BLEND);
    glBlendEquation(&mut s.c, eq);
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
    glBlendBarrier(&mut s.c);
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
}

fn fb_fetch(s: &mut Sc, depth_stencil: bool) {
    s.step("setup");
    let fs = if depth_stencil {
        "#version 320 es\n#extension GL_EXT_shader_framebuffer_fetch : require\n#extension GL_ARM_shader_framebuffer_fetch_depth_stencil : require\nprecision highp float;\nlayout(location = 0) inout highp vec4 c;\nvoid main() { c = c * 0.5 + vec4(gl_LastFragDepthARM * 0.1, float(gl_LastFragStencilARM) * 0.01, 0.1, 0.0); }\n"
    } else {
        "#version 320 es\n#extension GL_EXT_shader_framebuffer_fetch : require\nprecision highp float;\nlayout(location = 0) inout highp vec4 c;\nvoid main() { c = c * 0.5 + vec4(0.25); }\n"
    };
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS_ES), (GL_FRAGMENT_SHADER, fs)]);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    if !target(s, GL_RGBA8, 1) {
        return;
    }
    if depth_stencil {
        let mut rb = 0;
        // SAFETY: valid out pointer.
        unsafe { glGenRenderbuffers(&mut s.c, 1, &mut rb) };
        glBindRenderbuffer(&mut s.c, GL_RENDERBUFFER, rb);
        glRenderbufferStorage(&mut s.c, GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, 32, 32);
        glFramebufferRenderbuffer(&mut s.c, GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rb);
    }
    glClearColor(&mut s.c, 0.5, 0.5, 0.5, 1.0);
    glClear(&mut s.c, GL_COLOR_BUFFER_BIT);
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
}

fn interlock(s: &mut Sc, ord: &str) {
    s.step("setup");
    let fs = format!(
        "#version 450\n#extension GL_ARB_fragment_shader_interlock : require\nlayout({ord}) in;\nlayout(rgba8, binding = 0) coherent uniform image2D img;\nlayout(location = 0) out vec4 c;\n\
void main() {{ beginInvocationInterlockARB(); vec4 o = imageLoad(img, ivec2(gl_FragCoord.xy)); imageStore(img, ivec2(gl_FragCoord.xy), o + vec4(0.1)); endInvocationInterlockARB(); c = vec4(1.0); }}\n"
    );
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, fs.as_str())]);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    let img = s.tex2d(GL_RGBA8, 32, 32);
    glBindImageTexture(&mut s.c, 0, img, 0, 0, 0, GL_READ_WRITE, GL_RGBA8);
    let t = s.tex2d(GL_RGBA8, 32, 32);
    s.fbo_color(t);
    glViewport(&mut s.c, 0, 0, 32, 32);
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
}

fn image_feedback(s: &mut Sc, blend: bool) {
    s.step("setup");
    let fs = "#version 450\nlayout(rgba8, binding = 0) uniform image2D img;\nlayout(location = 0) out vec4 c;\nvoid main() { imageStore(img, ivec2(gl_FragCoord.xy), vec4(0.0, 1.0, 0.0, 1.0)); c = vec4(1.0, 0.0, 0.0, 0.5); }\n";
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, fs)]);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    let t = s.tex2d(GL_RGBA8, 32, 32);
    s.fbo_color(t);
    glViewport(&mut s.c, 0, 0, 32, 32);
    glBindImageTexture(&mut s.c, 0, t, 0, 0, 0, GL_READ_WRITE, GL_RGBA8);
    if blend {
        s.en(GL_BLEND);
        glBlendFunc(&mut s.c, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glColorMask(&mut s.c, 1, 0, 1, 1);
    }
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
}

fn layered(s: &mut Sc, how: &str, target_kind: GLenum) {
    s.step("setup");
    let vs_layer = "#version 450\n#extension GL_ARB_shader_viewport_layer_array : require\nlayout(location = 0) in vec4 pos;\nvoid main() { gl_Position = pos; gl_Layer = gl_InstanceID; }\n";
    let gs = format!(
        "#version 450\nlayout(triangles, invocations = 2) in;\nlayout(triangle_strip, max_vertices = 3) out;\nvoid main() {{ for (int i = 0; i < 3; i++) {{ gl_Position = gl_in[i].gl_Position; gl_Layer = gl_InvocationID; {} EmitVertex(); }} EndPrimitive(); }}\n",
        if how == "gsvp" { "gl_ViewportIndex = 0;" } else { "" }
    );
    let fs = "#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(1.0, 0.5, 0.0, 1.0); }\n";
    let stages: Vec<(GLenum, &str)> = if how == "vs" {
        vec![(GL_VERTEX_SHADER, vs_layer), (GL_FRAGMENT_SHADER, fs)]
    } else {
        vec![(GL_VERTEX_SHADER, VS_POS), (GL_GEOMETRY_SHADER, gs.as_str()), (GL_FRAGMENT_SHADER, fs)]
    };
    let p = s.program(&stages);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    let mut t = 0;
    // SAFETY: valid out pointer.
    unsafe { glGenTextures(&mut s.c, 1, &mut t) };
    glBindTexture(&mut s.c, target_kind, t);
    match target_kind {
        GL_TEXTURE_2D_ARRAY => glTexStorage3D(&mut s.c, target_kind, 1, GL_RGBA8, 16, 16, 4),
        GL_TEXTURE_3D => glTexStorage3D(&mut s.c, target_kind, 1, GL_RGBA8, 16, 16, 4),
        _ => glTexStorage2D(&mut s.c, target_kind, 1, GL_RGBA8, 16, 16),
    }
    let mut f = 0;
    // SAFETY: valid out pointer.
    unsafe { glGenFramebuffers(&mut s.c, 1, &mut f) };
    glBindFramebuffer(&mut s.c, GL_FRAMEBUFFER, f);
    glFramebufferTexture(&mut s.c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0);
    glViewport(&mut s.c, 0, 0, 16, 16);
    if !s.framebuffer_complete() {
        s.problem("layered framebuffer incomplete");
        return;
    }
    s.step("draw");
    if how == "vs" {
        glDrawArraysInstanced(&mut s.c, GL_TRIANGLES, 0, 3, 2);
    } else {
        glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
    }
}

fn multiview(s: &mut Sc, views: i32) {
    s.step("setup");
    let vs = format!(
        "#version 320 es\n#extension GL_OVR_multiview2 : require\nlayout(num_views = {views}) in;\nlayout(location = 0) in vec4 pos;\nvoid main() {{ gl_Position = pos + vec4(float(gl_ViewID_OVR) * 0.1, 0.0, 0.0, 0.0); }}\n"
    );
    let fs = "#version 320 es\n#extension GL_OVR_multiview2 : require\nprecision highp float;\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(float(gl_ViewID_OVR) * 0.25, 0.0, 0.0, 1.0); }\n";
    let p = s.program(&[(GL_VERTEX_SHADER, vs.as_str()), (GL_FRAGMENT_SHADER, fs)]);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    let mut t = 0;
    // SAFETY: valid out pointer.
    unsafe { glGenTextures(&mut s.c, 1, &mut t) };
    glBindTexture(&mut s.c, GL_TEXTURE_2D_ARRAY, t);
    glTexStorage3D(&mut s.c, GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 16, 16, views);
    let mut f = 0;
    // SAFETY: valid out pointer.
    unsafe { glGenFramebuffers(&mut s.c, 1, &mut f) };
    glBindFramebuffer(&mut s.c, GL_FRAMEBUFFER, f);
    glFramebufferTextureMultiviewOVR(&mut s.c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, 0, views);
    glViewport(&mut s.c, 0, 0, 16, 16);
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
}

fn ms(s: &mut Sc, samples: i32, variant: &str) {
    s.step("setup");
    let (head, body, out) = match variant {
        "sample_id" => ("", "c = vec4(float(gl_SampleID) / 16.0, gl_SamplePosition.x, 0.0, 1.0);", ""),
        "a2c" | "a2one" => ("", "c = vec4(1.0, 0.0, 0.0, 0.5);", ""),
        "sample_mask" => ("", "gl_SampleMask[0] = 0x5; c = vec4(1.0, 0.0, 0.0, 1.0);", ""),
        _ => ("", "c = vec4(1.0, 0.0, 0.0, 1.0);", ""),
    };
    let _ = (head, out);
    let fs = format!("#version 450\nlayout(location = 0) out vec4 c;\nvoid main() {{ {body} }}\n");
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, fs.as_str())]);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    if variant == "ms_texture_fetch" {
        // Draw into a multisampled texture, then read its samples in a second draw.
        let mut t = 0;
        // SAFETY: valid out pointer.
        unsafe { glGenTextures(&mut s.c, 1, &mut t) };
        glBindTexture(&mut s.c, GL_TEXTURE_2D_MULTISAMPLE, t);
        glTexStorage2DMultisample(&mut s.c, GL_TEXTURE_2D_MULTISAMPLE, samples, GL_RGBA8, 32, 32, 1);
        let mut f = 0;
        // SAFETY: valid out pointer.
        unsafe { glGenFramebuffers(&mut s.c, 1, &mut f) };
        glBindFramebuffer(&mut s.c, GL_FRAMEBUFFER, f);
        glFramebufferTexture2D(&mut s.c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, t, 0);
        glViewport(&mut s.c, 0, 0, 32, 32);
        s.step("draw into the multisample texture");
        glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
        let fetch = "#version 450\nlayout(binding = 0) uniform sampler2DMS tex;\nlayout(location = 0) out vec4 c;\nvoid main() { vec4 a = vec4(0.0); for (int i = 0; i < textureSamples(tex); i++) a += texelFetch(tex, ivec2(gl_FragCoord.xy), i); c = a / float(textureSamples(tex)); }\n";
        let p2 = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, fetch)]);
        glUseProgram(&mut s.c, p2);
        glActiveTexture(&mut s.c, GL_TEXTURE0);
        glBindTexture(&mut s.c, GL_TEXTURE_2D_MULTISAMPLE, t);
        let t2 = s.tex2d(GL_RGBA8, 32, 32);
        s.fbo_color(t2);
        glViewport(&mut s.c, 0, 0, 32, 32);
        s.step("fetch the samples");
        glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
        return;
    }
    if variant == "depth" {
        let mut rb = 0;
        // SAFETY: valid out pointer.
        unsafe { glGenRenderbuffers(&mut s.c, 1, &mut rb) };
        glBindRenderbuffer(&mut s.c, GL_RENDERBUFFER, rb);
        glRenderbufferStorageMultisample(&mut s.c, GL_RENDERBUFFER, samples, GL_RGBA8, 32, 32);
        let mut db = 0;
        // SAFETY: valid out pointer.
        unsafe { glGenRenderbuffers(&mut s.c, 1, &mut db) };
        glBindRenderbuffer(&mut s.c, GL_RENDERBUFFER, db);
        glRenderbufferStorageMultisample(&mut s.c, GL_RENDERBUFFER, samples, GL_DEPTH24_STENCIL8, 32, 32);
        let mut f = 0;
        // SAFETY: valid out pointer.
        unsafe { glGenFramebuffers(&mut s.c, 1, &mut f) };
        glBindFramebuffer(&mut s.c, GL_FRAMEBUFFER, f);
        glFramebufferRenderbuffer(&mut s.c, GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
        glFramebufferRenderbuffer(&mut s.c, GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, db);
        glViewport(&mut s.c, 0, 0, 32, 32);
        s.en(GL_DEPTH_TEST);
        s.en(GL_STENCIL_TEST);
        glClear(&mut s.c, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        s.step("draw");
        glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
        return;
    }
    if !target(s, GL_RGBA8, samples) {
        return;
    }
    match variant {
        "sample_shading" => {
            s.en(GL_SAMPLE_SHADING);
            glMinSampleShading(&mut s.c, 1.0);
        }
        "a2c" => s.en(GL_SAMPLE_ALPHA_TO_COVERAGE),
        "a2one" => s.en(GL_SAMPLE_ALPHA_TO_ONE),
        "sample_mask" => {
            s.en(GL_SAMPLE_MASK);
            glSampleMaski(&mut s.c, 0, 0x3);
        }
        _ => {}
    }
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
    // Resolve to the default framebuffer.
    s.step("resolve");
    glBindFramebuffer(&mut s.c, GL_READ_FRAMEBUFFER, 0);
}

fn early(s: &mut Sc, early_tests: bool, image: bool) {
    s.step("setup");
    let layout = if early_tests { "layout(early_fragment_tests) in;\n" } else { "" };
    let store = if image { "imageStore(img, ivec2(gl_FragCoord.xy), vec4(1.0));" } else { "" };
    let fs = format!("#version 450\n{layout}layout(rgba8, binding = 0) writeonly uniform image2D img;\nlayout(location = 0) out vec4 c;\nvoid main() {{ {store} c = vec4(1.0); }}\n");
    let p = s.program(&[(GL_VERTEX_SHADER, VS_POS), (GL_FRAGMENT_SHADER, fs.as_str())]);
    glUseProgram(&mut s.c, p);
    fullscreen(s);
    let img = s.tex2d(GL_RGBA8, 64, 64);
    glBindImageTexture(&mut s.c, 0, img, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
    s.en(GL_DEPTH_TEST);
    s.en(GL_STENCIL_TEST);
    glStencilFunc(&mut s.c, GL_EQUAL, 0, 0xff);
    glClear(&mut s.c, GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    s.step("draw");
    glDrawArrays(&mut s.c, GL_TRIANGLES, 0, 3);
}
