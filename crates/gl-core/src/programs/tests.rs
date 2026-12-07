//! Unit tests of the programs subsystem (shaders, programs, named strings, ARB handles).

use super::shaders::BUILTIN_CONSTANT_PNAMES;
use super::*;
use crate::context::{test_context, test_context_with};

const VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nout vec4 v;\nvoid main() { v = pos; gl_Position = pos; }\n";
const FS: &str = "#version 450\nin vec4 v;\nlayout(location = 0) out vec4 c;\nvoid main() { c = v; }\n";

#[test]
fn native_half_float_can_be_disabled_per_context() {
    let adapter = std::sync::Arc::new(gpu::testing::NullAdapter::with_features([gpu::Feature::ShaderF16].into_iter().collect()));
    let mut a = Context::new(adapter.clone(), &crate::ContextAttribs::default(), None);
    let mut b = Context::new(adapter, &crate::ContextAttribs::default(), None);
    assert_eq!(a.glsl_options().features.shader_f16, Some(true));
    a.set_shader_f16_enabled(false);
    assert_eq!(a.glsl_options().features.shader_f16, Some(false));
    assert_eq!(b.glsl_options().features.shader_f16, Some(true));
    a.set_shader_f16_enabled(true);
    assert_eq!(a.glsl_options().features.shader_f16, Some(true));
}

fn shader(c: &mut Context, ty: GLenum, src: &str) -> u32 {
    let s = c.create_shader(ty).unwrap();
    c.shader_source(s, 1, &[src.to_string()]).unwrap();
    c.compile_shader(s).unwrap();
    s
}

fn status(c: &mut Context, s: u32) -> bool {
    c.get_shader_iv(s, GL_COMPILE_STATUS).unwrap() == 1
}

fn linked(c: &mut Context, p: u32) -> bool {
    c.get_program_iv(p, GL_LINK_STATUS).unwrap().as_slice()[0] == crate::Value::Int(1)
}

fn program(c: &mut Context, vs: &str, fs: &str) -> u32 {
    let v = shader(c, GL_VERTEX_SHADER, vs);
    let f = shader(c, GL_FRAGMENT_SHADER, fs);
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    c.link_program(p).unwrap();
    p
}

use crate::types::GLenum;
use crate::Context;

#[test]
fn compile_status_and_info_log() {
    let (mut c, _) = test_context();
    let s = shader(&mut c, GL_VERTEX_SHADER, VS);
    assert!(status(&mut c, s), "{}", c.get_shader_info_log(s).unwrap());
    assert_eq!(c.get_shader_iv(s, GL_SHADER_TYPE).unwrap() as u32, GL_VERTEX_SHADER);
    assert_eq!(c.get_shader_iv(s, GL_INFO_LOG_LENGTH).unwrap(), 0);
    assert_eq!(c.get_shader_iv(s, GL_SHADER_SOURCE_LENGTH).unwrap(), VS.len() as i32 + 1);
    assert_eq!(c.get_shader_source(s).unwrap(), VS);
    let bad = shader(&mut c, GL_FRAGMENT_SHADER, "#version 450\nvoid main() { undeclared = 1; }\n");
    assert!(!status(&mut c, bad));
    let log = c.get_shader_info_log(bad).unwrap();
    assert!(log.contains("undeclared") && log.ends_with('\n'), "{log}");
    assert_eq!(c.get_shader_iv(bad, GL_INFO_LOG_LENGTH).unwrap(), log.len() as i32 + 1);
    assert_eq!(c.get_shader_iv(bad, GL_COMPLETION_STATUS_KHR).unwrap(), 1);
    assert_eq!(c.get_shader_iv(bad, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.create_shader(GL_TRIANGLES).unwrap_err().code, GL_INVALID_ENUM);
}

#[test]
fn shader_source_concatenates_and_validates() {
    let (mut c, _) = test_context();
    let s = c.create_shader(GL_VERTEX_SHADER).unwrap();
    c.shader_source(s, 2, &["abc".to_string(), "def".to_string()]).unwrap();
    assert_eq!(c.get_shader_source(s).unwrap(), "abcdef");
    assert_eq!(c.shader_source(s, -1, &[]).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.shader_source(999, 0, &[]).unwrap_err().code, GL_INVALID_VALUE);
    let p = c.create_program();
    assert_eq!(c.shader_source(p, 0, &[]).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn link_ok_and_failures() {
    let (mut c, _) = test_context();
    let p = program(&mut c, VS, FS);
    assert!(linked(&mut c, p), "{}", c.get_program_info_log(p).unwrap());
    assert_eq!(c.get_program_iv(p, GL_ATTACHED_SHADERS).unwrap().as_slice()[0], crate::Value::Int(2));
    // A fragment input without a vertex output fails the link.
    let bad = program(&mut c, VS, "#version 450\nin vec4 missing;\nlayout(location = 0) out vec4 c;\nvoid main() { c = missing; }\n");
    assert!(!linked(&mut c, bad));
    let log = c.get_program_info_log(bad).unwrap();
    assert!(log.starts_with("error: "), "{log}");
    // No main(): the shader itself fails to compile or the link reports it.
    let nm = program(&mut c, "#version 450\nvoid f() {}\n", FS);
    assert!(!linked(&mut c, nm));
    // Linking a program with an uncompiled shader.
    let u = c.create_shader(GL_VERTEX_SHADER).unwrap();
    let q = c.create_program();
    c.attach_shader(q, u).unwrap();
    c.link_program(q).unwrap();
    assert_eq!(c.get_program_info_log(q).unwrap(), "error: attached vertex shader is not compiled\n");
    assert_eq!(c.link_program(u).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.link_program(777).unwrap_err().code, GL_INVALID_VALUE);
    // Relinking works; the generation counts.
    c.link_program(p).unwrap();
    let share = c.share.clone();
    let t = share.lock();
    assert_eq!(t.program(p, "t").unwrap().link_generation, 2);
}

#[test]
fn link_reflection_counts() {
    let (mut c, _) = test_context();
    let fs = "#version 450\nuniform vec4 tint;\nuniform Blk { vec4 k; };\nin vec4 v;\nlayout(location = 0) out vec4 c;\nvoid main() { c = v * tint + k; }\n";
    let p = program(&mut c, VS, fs);
    assert!(linked(&mut c, p), "{}", c.get_program_info_log(p).unwrap());
    let geti = |c: &mut Context, pn| c.get_program_iv(p, pn).unwrap().as_slice()[0];
    assert_eq!(geti(&mut c, GL_ACTIVE_ATTRIBUTES), crate::Value::Int(1));
    assert_eq!(geti(&mut c, GL_ACTIVE_ATTRIBUTE_MAX_LENGTH), crate::Value::Int(4));
    assert_eq!(geti(&mut c, GL_ACTIVE_UNIFORM_BLOCKS), crate::Value::Int(1));
    assert_eq!(geti(&mut c, GL_ACTIVE_UNIFORM_BLOCK_MAX_NAME_LENGTH), crate::Value::Int(4));
    assert_eq!(geti(&mut c, GL_PROGRAM_SEPARABLE), crate::Value::Int(0));
    assert_eq!(geti(&mut c, GL_TRANSFORM_FEEDBACK_BUFFER_MODE), crate::Value::Int(i64::from(GL_INTERLEAVED_ATTRIBS)));
    assert_eq!(c.get_program_iv(p, GL_COMPUTE_WORK_GROUP_SIZE).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_program_iv(p, GL_GEOMETRY_VERTICES_OUT).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_program_iv(p, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    let share = c.share.clone();
    let t = share.lock();
    let pr = t.program(p, "t").unwrap();
    assert!(pr.uniform_location_names.contains_key("tint"));
    assert_eq!(pr.ubo_bindings.len(), 1);
    assert!(pr.snapshot_present());
}

impl Program {
    fn snapshot_present(&self) -> bool {
        self.binary_snapshot.as_ref().is_some_and(|s| s.shaders.len() == 2)
    }
}

#[test]
fn compute_program_work_group_size() {
    let (mut c, _) = test_context();
    let cs = shader(&mut c, GL_COMPUTE_SHADER, "#version 450\nlayout(local_size_x = 4, local_size_y = 2) in;\nvoid main() {}\n");
    assert!(status(&mut c, cs), "{}", c.get_shader_info_log(cs).unwrap());
    let p = c.create_program();
    c.attach_shader(p, cs).unwrap();
    c.link_program(p).unwrap();
    assert!(linked(&mut c, p), "{}", c.get_program_info_log(p).unwrap());
    let v = c.get_program_iv(p, GL_COMPUTE_WORK_GROUP_SIZE).unwrap();
    assert_eq!(v.as_slice(), &[crate::Value::Int(4), crate::Value::Int(2), crate::Value::Int(1)]);
}

#[test]
fn attach_detach_rules() {
    let (mut c, _) = test_context();
    let v = shader(&mut c, GL_VERTEX_SHADER, VS);
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    assert_eq!(c.attach_shader(p, v).unwrap_err().code, GL_INVALID_OPERATION);
    // Desktop GL allows several shaders of a type.
    let v2 = shader(&mut c, GL_VERTEX_SHADER, VS);
    c.attach_shader(p, v2).unwrap();
    assert_eq!(c.get_attached_shaders(p).unwrap(), vec![v, v2]);
    // A program is no shader, a shader no program, unknown names are INVALID_VALUE.
    assert_eq!(c.attach_shader(p, p).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.attach_shader(v, v).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.attach_shader(p, 4242).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.attach_shader(4242, v).unwrap_err().code, GL_INVALID_VALUE);
    c.detach_shader(p, v2).unwrap();
    assert_eq!(c.detach_shader(p, v2).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_attached_shaders(p).unwrap(), vec![v]);
    assert_eq!(c.get_attached_shaders(v).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn shared_name_space() {
    let (mut c, _) = test_context();
    let s = c.create_shader(GL_VERTEX_SHADER).unwrap();
    let p = c.create_program();
    assert_ne!(s, p);
    assert!(c.is_shader(s) && !c.is_program(s));
    assert!(c.is_program(p) && !c.is_shader(p));
    assert!(!c.is_shader(0) && !c.is_program(0) && !c.is_shader(99));
    assert_eq!(c.delete_shader(p).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.delete_program(s).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.delete_shader(99).unwrap_err().code, GL_INVALID_VALUE);
    c.delete_shader(0).unwrap();
    c.delete_program(0).unwrap();
}

#[test]
fn deferred_deletion_of_shaders_and_programs() {
    let (mut c, _) = test_context();
    let v = shader(&mut c, GL_VERTEX_SHADER, VS);
    let f = shader(&mut c, GL_FRAGMENT_SHADER, FS);
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    c.link_program(p).unwrap();
    // An attached shader lives until detached or the program dies.
    c.delete_shader(v).unwrap();
    assert!(c.is_shader(v));
    assert_eq!(c.get_shader_iv(v, GL_DELETE_STATUS).unwrap(), 1);
    c.detach_shader(p, v).unwrap();
    assert!(!c.is_shader(v));
    // A current program lives until it is no longer used.
    c.use_program(p).unwrap();
    c.delete_program(p).unwrap();
    assert!(c.is_program(p));
    assert_eq!(c.get_program_iv(p, GL_DELETE_STATUS).unwrap().as_slice()[0], crate::Value::Int(1));
    c.delete_shader(f).unwrap();
    assert!(c.is_shader(f));
    c.use_program(0).unwrap();
    assert!(!c.is_program(p));
    assert!(!c.is_shader(f), "the attached shader dies with the program");
    // Not current: deleted at once.
    let q = c.create_program();
    c.delete_program(q).unwrap();
    assert!(!c.is_program(q));
}

#[test]
fn a_program_used_by_another_context_survives_deletion() {
    let (mut c, a) = test_context();
    let mut d = Context::new(a.clone(), &crate::ContextAttribs::default(), Some(c.share_group().clone()));
    let p = program(&mut c, VS, FS);
    assert!(linked(&mut c, p));
    d.use_program(p).unwrap();
    c.delete_program(p).unwrap();
    assert!(d.is_program(p), "context d still uses it");
    d.use_program(0).unwrap();
    assert!(!c.is_program(p));
    // A dying context releases its program too.
    let q = program(&mut c, VS, FS);
    d.use_program(q).unwrap();
    c.delete_program(q).unwrap();
    assert!(c.is_program(q));
    drop(d);
    assert!(!c.is_program(q));
}

#[test]
fn use_program_rules() {
    let (mut c, _) = test_context();
    let p = c.create_program();
    assert_eq!(c.use_program(p).unwrap_err().code, GL_INVALID_OPERATION);
    let s = c.create_shader(GL_VERTEX_SHADER).unwrap();
    assert_eq!(c.use_program(s).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.use_program(1234).unwrap_err().code, GL_INVALID_VALUE);
    let q = program(&mut c, VS, FS);
    c.use_program(q).unwrap();
    c.use_program(q).unwrap();
    {
        let share = c.share.clone();
        let t = share.lock();
        assert_eq!(t.program(q, "t").unwrap().use_count, 1);
    }
    assert_eq!(c.get_handle_arb(GL_PROGRAM_OBJECT_ARB).unwrap(), q);
}

#[test]
fn bind_locations_and_parameters() {
    let (mut c, _) = test_context();
    let p = c.create_program();
    c.bind_attrib_location(p, 3, "pos").unwrap();
    assert_eq!(c.bind_attrib_location(p, 3, "gl_Vertex").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.bind_attrib_location(p, 32, "x").unwrap_err().code, GL_INVALID_VALUE);
    c.bind_frag_data_location(p, 1, "c").unwrap();
    c.bind_frag_data_location_indexed(p, 0, 1, "d").unwrap();
    assert_eq!(c.bind_frag_data_location_indexed(p, 1, 1, "d").unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.bind_frag_data_location_indexed(p, 0, 2, "d").unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.bind_frag_data_location(p, 99, "d").unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.bind_frag_data_location(p, 0, "gl_x").unwrap_err().code, GL_INVALID_OPERATION);
    c.program_parameteri(p, GL_PROGRAM_SEPARABLE, 1).unwrap();
    assert_eq!(c.program_parameteri(p, GL_PROGRAM_SEPARABLE, 2).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.program_parameteri(p, 0x1234, 1).unwrap_err().code, GL_INVALID_ENUM);
    // ARB_geometry_shader4 parameters exist in compatibility contexts only.
    assert_eq!(c.program_parameteri(p, super::link::GS4_VERTICES_OUT, 3).unwrap_err().code, GL_INVALID_ENUM);
    let (mut k, _) = test_context_with(|a| a.profile = crate::Profile::Compatibility);
    let q = k.create_program();
    k.program_parameteri(q, super::link::GS4_VERTICES_OUT, 3).unwrap();
    assert_eq!(k.program_parameteri(q, super::link::GS4_VERTICES_OUT, 300).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(k.get_program_iv(q, super::link::GS4_VERTICES_OUT).unwrap().as_slice()[0], crate::Value::Int(3));
    // The attribute binding is applied at link.
    let v = shader(&mut c, GL_VERTEX_SHADER, "#version 450\nin vec4 pos;\nvoid main() { gl_Position = pos; }\n");
    let f = shader(&mut c, GL_FRAGMENT_SHADER, "#version 450\nout vec4 c;\nvoid main() { c = vec4(1); }\n");
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    c.link_program(p).unwrap();
    assert!(linked(&mut c, p), "{}", c.get_program_info_log(p).unwrap());
    let share = c.share.clone();
    let t = share.lock();
    let l = t.program(p, "t").unwrap().layout.as_ref().unwrap();
    assert_eq!(l.attributes[0].location, 3);
    assert_eq!(l.frag_outputs[0].location, 1);
    assert!(t.program(p, "t").unwrap().separable_linked);
}

#[test]
fn validate_program() {
    let (mut c, _) = test_context();
    let p = program(&mut c, VS, FS);
    c.validate_program(p).unwrap();
    assert_eq!(c.get_program_iv(p, GL_VALIDATE_STATUS).unwrap().as_slice()[0], crate::Value::Int(1));
    let q = c.create_program();
    c.validate_program(q).unwrap();
    assert_eq!(c.get_program_iv(q, GL_VALIDATE_STATUS).unwrap().as_slice()[0], crate::Value::Int(0));
}

#[test]
fn transform_feedback_varyings_layout() {
    let (mut c, _) = test_context();
    let v = shader(&mut c, GL_VERTEX_SHADER, "#version 450\nin vec4 pos;\nout vec3 a;\nout float b;\nvoid main() { a = pos.xyz; b = pos.w; gl_Position = pos; }\n");
    let f = shader(&mut c, GL_FRAGMENT_SHADER, "#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(1); }\n");
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    {
        let share = c.share.clone();
        let mut t = share.lock();
        let pr = t.program_mut(p, "t").unwrap();
        pr.tf_varyings = vec!["a".into(), "gl_SkipComponents1".into(), "b".into()];
    }
    c.link_program(p).unwrap();
    assert!(linked(&mut c, p), "{}", c.get_program_info_log(p).unwrap());
    let geti = |c: &mut Context, pn| c.get_program_iv(p, pn).unwrap().as_slice()[0];
    assert_eq!(geti(&mut c, GL_TRANSFORM_FEEDBACK_VARYINGS), crate::Value::Int(3));
    assert_eq!(geti(&mut c, GL_TRANSFORM_FEEDBACK_VARYING_MAX_LENGTH), crate::Value::Int(19));
    {
        let share = c.share.clone();
        let t = share.lock();
        let x = t.program(p, "t").unwrap().xfb.as_ref().unwrap();
        assert_eq!(x.strides, vec![20]);
        assert_eq!(x.items.len(), 2);
        assert_eq!((x.items[1].buffer, x.items[1].offset), (0, 16));
    }
    // An unknown varying fails the link with a message.
    {
        let share = c.share.clone();
        let mut t = share.lock();
        t.program_mut(p, "t").unwrap().tf_varyings = vec!["nope".into()];
    }
    c.link_program(p).unwrap();
    assert!(!linked(&mut c, p));
    assert!(c.get_program_info_log(p).unwrap().contains("'nope'"));
}

#[test]
fn named_strings_and_include() {
    let (mut c, _) = test_context();
    c.named_string(GL_SHADER_INCLUDE_ARB, Some("/a/./b/../shader"), Some("void f() {}xyz")).unwrap();
    assert!(c.is_named_string(Some("/a/shader")));
    assert!(!c.is_named_string(Some("/a")));
    assert!(!c.is_named_string(None));
    assert_eq!(c.get_named_string_iv(Some("/a/shader"), GL_NAMED_STRING_LENGTH_ARB).unwrap(), 15);
    assert_eq!(c.get_named_string_iv(Some("/a/shader"), GL_NAMED_STRING_TYPE_ARB).unwrap() as u32, GL_SHADER_INCLUDE_ARB);
    assert_eq!(c.get_named_string(Some("/a/shader")).unwrap(), "void f() {}xyz");
    for bad in ["path", "/path/to\tinclude", "/path$/to", "/path/\"to\"", "/path/<to>", "/path//to", "/path/to/", ""] {
        assert_eq!(c.named_string(GL_SHADER_INCLUDE_ARB, Some(bad), Some("")).unwrap_err().code, GL_INVALID_VALUE, "{bad}");
    }
    assert_eq!(c.named_string(GL_INVALID_OPERATION, Some("/p"), Some("")).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.named_string(GL_SHADER_INCLUDE_ARB, Some("/p"), None).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.delete_named_string(Some("/a")).unwrap_err().code, GL_INVALID_OPERATION);
    c.delete_named_string(Some("/a/shader")).unwrap();
    assert!(!c.is_named_string(Some("/a/shader")));
    assert_eq!(c.get_named_string_iv(Some("/x"), 0x1234).unwrap_err().code, GL_INVALID_OPERATION);

    // #include lookups: absolute, search paths, relative to the including string.
    c.named_string(GL_SHADER_INCLUDE_ARB, Some("/test path/colour.shader"), Some("vec4 colour() { return vec4(0.0, 1.0, 0.0, 1.0); }\n")).unwrap();
    c.named_string(GL_SHADER_INCLUDE_ARB, Some("/test path/to/../main.shader"), Some("#include \"colour.shader\"\nvoid main() { o = colour(); }\n")).unwrap();
    c.named_string(GL_SHADER_INCLUDE_ARB, Some("/defs"), Some("out vec4 o;\n")).unwrap();
    let ext = "#version 450\n#extension GL_ARB_shading_language_include : require\n";
    let s = c.create_shader(GL_FRAGMENT_SHADER).unwrap();
    c.shader_source(s, 1, &[format!("{ext}#include \"/defs\"\n#include \"main.shader\"\n")]).unwrap();
    c.compile_shader_include(s, &[Some("/test path".to_string())]).unwrap();
    assert!(status(&mut c, s), "{}", c.get_shader_info_log(s).unwrap());
    // Without the search path the relative include fails.
    c.compile_shader(s).unwrap();
    assert!(!status(&mut c, s));
    // Errors.
    assert_eq!(c.compile_shader_include(12345, &[]).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.compile_shader_include(s, &[None]).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.compile_shader_include(s, &[Some("/path/to/".into())]).unwrap_err().code, GL_INVALID_VALUE);
}

#[test]
fn path_helpers() {
    use super::include::{path_tokens, tree_location};
    assert_eq!(path_tokens(Some("/a/b"), true).unwrap(), ["a", "b"]);
    assert_eq!(path_tokens(Some("a/b"), false).unwrap(), ["a", "b"]);
    assert!(path_tokens(Some("a"), true).is_none());
    assert_eq!(tree_location(&["x".into(), "y".into()], &["..".into(), "z".into(), ".".into()]), "/x/z");
    assert_eq!(tree_location(&[], &[]), "/");
}

#[test]
fn arb_shader_objects() {
    let (mut c, _) = test_context();
    let s = c.create_shader(GL_VERTEX_SHADER).unwrap();
    let p = c.create_program();
    use crate::Value::Int;
    assert_eq!(c.get_object_parameter_iv_arb(s, GL_OBJECT_TYPE_ARB).unwrap().as_slice(), &[Int(i64::from(GL_SHADER_OBJECT_ARB))]);
    assert_eq!(c.get_object_parameter_iv_arb(p, GL_OBJECT_TYPE_ARB).unwrap().as_slice(), &[Int(i64::from(GL_PROGRAM_OBJECT_ARB))]);
    assert_eq!(c.get_object_parameter_iv_arb(s, GL_OBJECT_SUBTYPE_ARB).unwrap().as_slice(), &[Int(i64::from(GL_VERTEX_SHADER))]);
    assert_eq!(c.get_object_parameter_iv_arb(s, GL_LINK_STATUS).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_object_parameter_iv_arb(p, GL_COMPILE_STATUS).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_object_parameter_iv_arb(77, GL_OBJECT_TYPE_ARB).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_object_parameter_iv_arb(p, GL_LINK_STATUS).unwrap().as_slice(), &[Int(0)]);
    assert_eq!(c.get_info_log_arb(s).unwrap(), "");
    assert_eq!(c.get_info_log_arb(77).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_handle_arb(0x1234).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_handle_arb(GL_PROGRAM_OBJECT_ARB).unwrap(), 0);
    c.delete_object_arb(s).unwrap();
    c.delete_object_arb(p).unwrap();
    c.delete_object_arb(0).unwrap();
    assert_eq!(c.delete_object_arb(s).unwrap_err().code, GL_INVALID_VALUE);
    assert!(!c.is_shader(s) && !c.is_program(p));
}

#[test]
fn precision_format_and_compiler_threads() {
    let (mut c, _) = test_context();
    assert_eq!(c.get_shader_precision_format(GL_FRAGMENT_SHADER, GL_HIGH_FLOAT).unwrap(), ([127, 127], 23));
    assert_eq!(c.get_shader_precision_format(GL_VERTEX_SHADER, GL_MEDIUM_INT).unwrap(), ([31, 30], 0));
    assert_eq!(c.get_shader_precision_format(GL_COMPUTE_SHADER, GL_HIGH_FLOAT).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_shader_precision_format(GL_VERTEX_SHADER, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    let get = |c: &mut Context, p| c.get(p).unwrap().as_slice().to_vec();
    assert_eq!(get(&mut c, GL_MAX_SHADER_COMPILER_THREADS_KHR), [crate::Value::Int(-1)]);
    c.max_shader_compiler_threads(4);
    assert_eq!(get(&mut c, GL_MAX_SHADER_COMPILER_THREADS_KHR), [crate::Value::Int(4)]);
    c.max_shader_compiler_threads(0xffff_ffff);
    assert_eq!(get(&mut c, GL_MAX_SHADER_COMPILER_THREADS_KHR), [crate::Value::Int(-1)]);
}

#[test]
fn glget_of_program_state() {
    let (mut c, _) = test_context();
    let get = |c: &mut Context, p| c.get(p).unwrap().as_slice().to_vec();
    use crate::Value::{Enum, Int};
    assert_eq!(get(&mut c, GL_CURRENT_PROGRAM), [Int(0)]);
    let p = program(&mut c, VS, FS);
    c.use_program(p).unwrap();
    assert_eq!(get(&mut c, GL_CURRENT_PROGRAM), [Int(i64::from(p))]);
    assert_eq!(get(&mut c, GL_NUM_SHADER_BINARY_FORMATS), [Int(1)]);
    assert_eq!(get(&mut c, GL_SHADER_BINARY_FORMATS), [Enum(GL_SHADER_BINARY_FORMAT_SPIR_V)]);
    assert_eq!(get(&mut c, GL_NUM_PROGRAM_BINARY_FORMATS), [Int(1)]);
    assert_eq!(get(&mut c, GL_PROGRAM_BINARY_FORMATS), [Enum(GL_PROGRAM_BINARY_FORMAT_TWILIGHT)]);
    let (mut e, _) = test_context_with(|a| {
        a.profile = crate::Profile::Es;
        a.api_gles = true;
    });
    assert_eq!(get(&mut e, GL_NUM_SHADER_BINARY_FORMATS), [Int(0)]);
    assert!(get(&mut e, GL_SHADER_BINARY_FORMATS).is_empty());
}

#[test]
fn builtin_constants_come_from_glget() {
    let (mut c, _) = test_context();
    let missing: Vec<_> = BUILTIN_CONSTANT_PNAMES.iter().filter(|(_, p, _)| c.get(*p).is_err()).map(|(n, _, _)| *n).collect();
    // Limits glGet does not know yet are left to the translator's defaults (TS: only numeric values are used).
    eprintln!("built-in constants without a glGet value: {missing:?}");
    let o = c.glsl_options();
    assert_eq!(o.constants["gl_MaxDrawBuffers"], i64::from(c.get_limit(GL_MAX_DRAW_BUFFERS)));
    assert_eq!(o.constants["gl_MaxVertexOutputVectors"], c.get_limit(GL_MAX_VERTEX_OUTPUT_COMPONENTS) / 4);
    assert!(o.constants.contains_key("gl_MaxComputeWorkGroupSizeX"));
    assert!(o.defines.iter().any(|d| d == "GL_ARB_compute_shader"));
    assert!(!o.defines.iter().any(|d| d == "GL_ARB_compatibility"));
    assert!(o.es_extensions.is_some());
    assert!(!o.compile.default_es);
    c.programs.glsl_constant_overrides.insert("gl_MaxDrawBuffers".into(), 4);
    assert_eq!(c.glsl_options().constants["gl_MaxDrawBuffers"], 4);
    let (mut k, _) = test_context_with(|a| a.profile = crate::Profile::Compatibility);
    let ko = k.glsl_options();
    assert!(ko.compatibility && ko.defines.iter().any(|d| d == "GL_ARB_compatibility"));
    let (mut e, _) = test_context_with(|a| {
        a.profile = crate::Profile::Es;
        a.api_gles = true;
    });
    let eo = e.glsl_options();
    assert!(eo.compile.default_es && eo.compile.es_only && eo.defines.is_empty());
    assert_eq!(eo.compile.max_identifier_length, 1024);
}

#[test]
fn es_context_allows_one_shader_per_type() {
    let (mut c, _) = test_context_with(|a| {
        a.profile = crate::Profile::Es;
        a.api_gles = true;
    });
    let v = c.create_shader(GL_VERTEX_SHADER).unwrap();
    let v2 = c.create_shader(GL_VERTEX_SHADER).unwrap();
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    assert_eq!(c.attach_shader(p, v2).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.shader_binary(0, &[], GL_SHADER_BINARY_FORMAT_SPIR_V, &[], 0).unwrap_err().code, GL_INVALID_ENUM);
}

#[test]
fn multiple_shader_objects_per_stage_link_together() {
    let (mut c, _) = test_context();
    let v1 = shader(&mut c, GL_VERTEX_SHADER, "#version 450\nvec4 helper(vec4 x);\nlayout(location = 0) in vec4 pos;\nvoid main() { gl_Position = helper(pos); }\n");
    let v2 = shader(&mut c, GL_VERTEX_SHADER, "#version 450\nvec4 helper(vec4 x) { return x * 2.0; }\n");
    let f = shader(&mut c, GL_FRAGMENT_SHADER, "#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(1); }\n");
    let p = c.create_program();
    for s in [v1, v2, f] {
        c.attach_shader(p, s).unwrap();
    }
    c.link_program(p).unwrap();
    assert!(linked(&mut c, p), "{}", c.get_program_info_log(p).unwrap());
}

const SPV_VERT: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../test/fixtures/spirv/textured.vert.spv"));
const SPV_FRAG: &[u8] = include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../test/fixtures/spirv/textured.frag.spv"));

#[test]
fn spirv_binary_specialize_and_link() {
    let (mut c, _) = test_context();
    let v = c.create_shader(GL_VERTEX_SHADER).unwrap();
    let f = c.create_shader(GL_FRAGMENT_SHADER).unwrap();
    assert_eq!(c.shader_binary(1, &[v], 0x1234, SPV_VERT, SPV_VERT.len() as i32).unwrap_err().code, GL_INVALID_ENUM);
    // GL 4.6 section 7.2: several shaders of one type are allowed with the SPIR-V format.
    let v2 = c.create_shader(GL_VERTEX_SHADER).unwrap();
    c.shader_binary(2, &[v, v2], GL_SHADER_BINARY_FORMAT_SPIR_V, SPV_VERT, SPV_VERT.len() as i32).unwrap();
    assert_eq!(c.get_shader_iv(v2, GL_SPIR_V_BINARY).unwrap(), 1);
    assert_eq!(c.shader_binary(1, &[v], GL_SHADER_BINARY_FORMAT_SPIR_V, &[1, 2, 3], 3).unwrap_err().code, GL_INVALID_VALUE);
    c.shader_binary(1, &[v], GL_SHADER_BINARY_FORMAT_SPIR_V, SPV_VERT, SPV_VERT.len() as i32).unwrap();
    c.shader_binary(1, &[f], GL_SHADER_BINARY_FORMAT_SPIR_V, SPV_FRAG, SPV_FRAG.len() as i32).unwrap();
    assert_eq!(c.get_shader_iv(v, GL_SPIR_V_BINARY).unwrap(), 1);
    assert_eq!(c.get_shader_iv(v, GL_COMPILE_STATUS).unwrap(), 0);
    // glCompileShader on a SPIR-V shader is an error; specializing before a binary too.
    assert_eq!(c.compile_shader(v).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.specialize_shader(v, "nope", &[], &[], 0).unwrap_err().code, GL_INVALID_VALUE);
    c.specialize_shader(v, "main", &[], &[], 0).unwrap();
    assert_eq!(c.specialize_shader(v, "main", &[], &[], 0).unwrap_err().code, GL_INVALID_OPERATION);
    c.specialize_shader(f, "main", &[], &[], 0).unwrap();
    assert!(status(&mut c, v), "{}", c.get_shader_info_log(v).unwrap());
    assert!(status(&mut c, f), "{}", c.get_shader_info_log(f).unwrap());
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    c.link_program(p).unwrap();
    assert!(linked(&mut c, p), "{}", c.get_program_info_log(p).unwrap());
    {
        let share = c.share.clone();
        let t = share.lock();
        let pr = t.program(p, "t").unwrap();
        assert!(pr.from_spirv);
        assert!(pr.binary_snapshot.as_ref().unwrap().shaders[0].spirv.is_some());
    }
    // glShaderSource clears the SPIR-V state.
    c.shader_source(v, 1, &["#version 450\nvoid main() { gl_Position = vec4(0); }\n".into()]).unwrap();
    assert_eq!(c.get_shader_iv(v, GL_SPIR_V_BINARY).unwrap(), 0);
    assert_eq!(c.specialize_shader(v, "main", &[], &[], 0).unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn shader_binary_removes_the_source_string() {
    let (mut c, _) = test_context();
    let v = shader(&mut c, GL_VERTEX_SHADER, "#version 450\nvoid main() { gl_Position = vec4(0); }\n");
    assert!(c.get_shader_iv(v, GL_SHADER_SOURCE_LENGTH).unwrap() > 0);
    c.shader_binary(1, &[v], GL_SHADER_BINARY_FORMAT_SPIR_V, SPV_VERT, SPV_VERT.len() as i32).unwrap();
    assert_eq!(c.get_shader_iv(v, GL_SHADER_SOURCE_LENGTH).unwrap(), 0);
    assert_eq!(c.get_shader_source(v).unwrap(), "");
    assert_eq!(c.get_shader_iv(v, GL_COMPILE_STATUS).unwrap(), 0);
}

#[test]
fn spirv_and_glsl_shaders_do_not_link_together() {
    let (mut c, _) = test_context();
    let v = c.create_shader(GL_VERTEX_SHADER).unwrap();
    c.shader_binary(1, &[v], GL_SHADER_BINARY_FORMAT_SPIR_V, SPV_VERT, SPV_VERT.len() as i32).unwrap();
    c.specialize_shader(v, "main", &[], &[], 0).unwrap();
    assert!(status(&mut c, v), "{}", c.get_shader_info_log(v).unwrap());
    let f = shader(&mut c, GL_FRAGMENT_SHADER, "#version 450\nlayout(location = 0) out vec4 o;\nvoid main() { o = vec4(1); }\n");
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    c.link_program(p).unwrap();
    // GL 4.6 section 7.3: the attached shaders do not all have the same SPIR_V_BINARY state.
    assert!(!linked(&mut c, p));
}

#[test]
fn gl_vertex_and_generic_attribute_zero_do_not_link_together() {
    let (mut c, _) = test_context_with(|a| a.profile = crate::Profile::Compatibility);
    let vs = "#version 120\nattribute vec4 a;\nvoid main() { gl_Position = gl_Vertex + a; }\n";
    let fs = "#version 120\nvoid main() { gl_FragColor = vec4(1.0); }\n";
    let p = program(&mut c, vs, fs);
    assert!(linked(&mut c, p), "{}", c.get_program_info_log(p).unwrap());
    // GL 4.6 section 11.1.1: an attribute bound to generic attribute 0 aliases gl_Vertex.
    c.bind_attrib_location(p, 0, "a").unwrap();
    c.link_program(p).unwrap();
    assert!(!linked(&mut c, p));
    let q = program(&mut c, "#version 330 compatibility\nlayout(location = 0) in vec4 a;\nvoid main() { gl_Position = gl_Vertex + a; }\n", fs);
    assert!(!linked(&mut c, q));
}
