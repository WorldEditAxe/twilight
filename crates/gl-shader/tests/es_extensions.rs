//! ESSL extensions of a native OpenGL ES context: the extension macro, `#extension` acceptance and the built-ins they add.
use gl_shader::translator::{compile_glsl, ShaderStage, TranslateOptions};

fn native_es(src: &str, stage: ShaderStage, exts: &[&str]) -> (bool, String) {
    let opts = TranslateOptions {
        default_es: true,
        es_only: true,
        es_extensions: Some(exts.iter().map(|s| s.to_string()).collect()),
        ..Default::default()
    };
    let r = compile_glsl(src, stage, &opts);
    (r.ok, r.log)
}

const DRAW_INSTANCED_100: &str = "#version 100
#extension GL_EXT_draw_instanced : enable
attribute float a;
void main() { gl_Position = vec4(a + float(gl_InstanceIDEXT)); }
";

#[test]
fn draw_instanced_essl_100_gl_instance_id_ext() {
    let (ok, log) = native_es(DRAW_INSTANCED_100, ShaderStage::Vertex, &["GL_EXT_draw_instanced"]);
    assert!(ok, "{log}");
    // A context without the extension rejects a required GL_EXT_draw_instanced (and so its built-in).
    let required = DRAW_INSTANCED_100.replace("enable", "require");
    let (ok, log) = native_es(&required, ShaderStage::Vertex, &[]);
    assert!(!ok);
    assert!(log.contains("GL_EXT_draw_instanced' is not supported"), "{log}");
}

#[test]
fn draw_instanced_essl_300_gl_instance_id_ext() {
    let src = "#version 300 es
#extension GL_EXT_draw_instanced : require
void main() { gl_Position = vec4(float(gl_InstanceIDEXT)); }
";
    let (ok, log) = native_es(src, ShaderStage::Vertex, &["GL_EXT_draw_instanced"]);
    assert!(ok, "{log}");
}

const FETCH_READ_100: &str = "#version 100
#extension GL_EXT_shader_framebuffer_fetch : enable
void main() { gl_FragData[0] = gl_LastFragData[0] + vec4(0.5); }
";

#[test]
fn framebuffer_fetch_builtin_needs_the_coherent_extension() {
    let frag = ShaderStage::Fragment;
    let (ok, log) = native_es(FETCH_READ_100, frag, &["GL_EXT_shader_framebuffer_fetch"]);
    assert!(ok, "{log}");
    // The non-coherent extension alone has no gl_LastFragData: it must be redeclared with layout(noncoherent).
    let nc_only = FETCH_READ_100.replace("GL_EXT_shader_framebuffer_fetch :", "GL_EXT_shader_framebuffer_fetch_non_coherent :");
    let (ok, log) = native_es(&nc_only, frag, &["GL_EXT_shader_framebuffer_fetch_non_coherent"]);
    assert!(!ok);
    assert!(log.contains("gl_LastFragData"), "{log}");
}

#[test]
fn framebuffer_fetch_redeclaration_essl_100() {
    let frag = ShaderStage::Fragment;
    // Precision redeclaration (EXT_shader_framebuffer_fetch), then reads through the redeclared name.
    let redecl = "#version 100
#extension GL_EXT_shader_framebuffer_fetch : enable
highp vec4 gl_LastFragData[gl_MaxDrawBuffers];
void main() { gl_FragData[0] = gl_LastFragData[0]; }
";
    let (ok, log) = native_es(redecl, frag, &["GL_EXT_shader_framebuffer_fetch"]);
    assert!(ok, "{log}");
    // layout(noncoherent) redeclaration (EXT_shader_framebuffer_fetch_non_coherent).
    let nc = "#version 100
#extension GL_EXT_shader_framebuffer_fetch_non_coherent : enable
layout(noncoherent) mediump vec4 gl_LastFragData[gl_MaxDrawBuffers];
void main() { gl_FragData[0] = gl_LastFragData[0]; }
";
    let (ok, log) = native_es(nc, frag, &["GL_EXT_shader_framebuffer_fetch_non_coherent"]);
    assert!(ok, "{log}");
    // layout(noncoherent) needs the non-coherent extension, not the coherent one.
    // (Without the non-coherent extension, layout is not a qualifier keyword of ESSL 1.00 at all.)
    let coherent_only = "#version 100
#extension GL_EXT_shader_framebuffer_fetch : enable
layout(noncoherent) mediump vec4 gl_LastFragData[gl_MaxDrawBuffers];
void main() { gl_FragData[0] = gl_LastFragData[0]; }
";
    let (ok, log) = native_es(coherent_only, frag, &["GL_EXT_shader_framebuffer_fetch"]);
    assert!(!ok);
    assert!(log.contains("layout"), "{log}");
}
