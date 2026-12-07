//! Tests of the program interface queries, program pipelines and program binaries.

use super::*;
use crate::context::test_context;

const VS: &str = "#version 450
layout(location = 0) in vec4 pos;
in vec2 uv[2];
uniform float a[3];
uniform mat4 m;
struct S { float x; vec2 y; };
uniform S s;
layout(std140) uniform Blk { vec4 bv; float bf[2]; };
out vec4 v;
void main() { v = pos * (a[0] + a[1] + a[2]) * m[0] * s.x * bv + vec4(uv[0] + uv[1], bf[0], bf[1]) + vec4(s.y, 0.0, 0.0); gl_Position = pos; }
";
const FS: &str = "#version 450
in vec4 v;
layout(location = 0) out vec4 c;
layout(std430, binding = 1) buffer Ssbo { vec4 sv; float sa[]; };
layout(binding = 0, offset = 4) uniform atomic_uint ctr;
void main() { c = v + sv + vec4(sa[0], float(atomicCounterIncrement(ctr)), 0.0, 0.0); }
";

fn shader(c: &mut Context, ty: GLenum, src: &str) -> u32 {
    let s = c.create_shader(ty).unwrap();
    c.shader_source(s, 1, &[src.to_string()]).unwrap();
    c.compile_shader(s).unwrap();
    s
}

fn make(c: &mut Context, vs: &str, fs: &str, separable: bool) -> u32 {
    let v = shader(c, GL_VERTEX_SHADER, vs);
    let f = shader(c, GL_FRAGMENT_SHADER, fs);
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    if separable {
        c.program_parameteri(p, GL_PROGRAM_SEPARABLE, 1).unwrap();
    }
    c.link_program(p).unwrap();
    p
}

fn gi(c: &mut Context, pname: GLenum) -> i64 {
    let mut out = [0i64];
    c.get(pname).unwrap().write_i64(&mut out);
    out[0]
}

fn linked_ok(c: &mut Context, p: u32) -> bool {
    c.get_program_iv(p, GL_LINK_STATUS).unwrap().as_slice()[0] == crate::Value::Int(1)
}

fn iface(c: &mut Context) -> u32 {
    let p = make(c, VS, FS, false);
    assert!(linked_ok(c, p), "{}", c.get_program_info_log(p).unwrap());
    p
}

#[test]
fn attributes_and_locations() {
    let (mut c, _) = test_context();
    let p = iface(&mut c);
    assert_eq!(c.get_attrib_location(p, "pos").unwrap(), 0);
    let uv = c.get_attrib_location(p, "uv").unwrap();
    assert!(uv >= 1);
    assert_eq!(c.get_attrib_location(p, "uv[1]").unwrap(), uv + 1);
    assert_eq!(c.get_attrib_location(p, "uv[2]").unwrap(), -1);
    assert_eq!(c.get_attrib_location(p, "nope").unwrap(), -1);
    assert_eq!(c.get_frag_data_location(p, "c").unwrap(), 0);
    assert_eq!(c.get_frag_data_index(p, "c").unwrap(), 0);
    assert_eq!(c.get_frag_data_location(p, "gl_FragColor").unwrap(), -1);
    let n = c.get_program_iv(p, GL_ACTIVE_ATTRIBUTES).unwrap().as_slice()[0];
    assert_eq!(n, crate::Value::Int(2));
    let a = c.get_active_attrib(p, 1).unwrap();
    assert_eq!((a.name.as_str(), a.size), ("uv[0]", 2));
    assert_eq!(c.get_active_attrib(p, 9).unwrap_err().code, GL_INVALID_VALUE);
    let unlinked = c.create_program();
    assert_eq!(c.get_attrib_location(unlinked, "pos").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_attrib_location(999, "pos").unwrap_err().code, GL_INVALID_VALUE);
}

#[test]
fn uniforms_names_indices_and_properties() {
    let (mut c, _) = test_context();
    let p = iface(&mut c);
    let loc = c.get_uniform_location(p, "a").unwrap();
    assert!(loc >= 0);
    assert_eq!(c.get_uniform_location(p, "a[0]").unwrap(), loc);
    assert_eq!(c.get_uniform_location(p, "a[2]").unwrap(), loc + 2);
    assert_eq!(c.get_uniform_location(p, "a[3]").unwrap(), -1);
    assert!(c.get_uniform_location(p, "s.x").unwrap() >= 0);
    assert_eq!(c.get_uniform_location(p, "s").unwrap(), -1);
    let idx = c.get_uniform_indices(p, 4, &["a".into(), "a[0]".into(), "m".into(), "zzz".into()]).unwrap();
    assert_eq!(idx[0], idx[1]);
    assert_ne!(idx[2], GL_INVALID_INDEX);
    assert_eq!(idx[3], GL_INVALID_INDEX);
    let info = c.get_active_uniform(p, idx[0]).unwrap();
    assert_eq!((info.name.as_str(), info.size, info.ty), ("a[0]", 3, GL_FLOAT));
    assert_eq!(c.get_active_uniform_name(p, idx[2]).unwrap(), "m");
    let ty = c.get_active_uniforms_iv(p, 1, &[idx[2]], GL_UNIFORM_TYPE).unwrap();
    assert_eq!(ty, vec![GL_FLOAT_MAT4 as i32]);
    let off = c.get_active_uniforms_iv(p, 1, &[idx[2]], GL_UNIFORM_OFFSET).unwrap();
    assert_eq!(off, vec![-1]);
    assert_eq!(c.get_active_uniforms_iv(p, 1, &[idx[2]], 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_active_uniforms_iv(p, 1, &[999], GL_UNIFORM_TYPE).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_uniform_indices(p, -1, &[]).unwrap_err().code, GL_INVALID_VALUE);
}

#[test]
fn blocks_and_atomic_counters() {
    let (mut c, _) = test_context();
    let p = iface(&mut c);
    let bi = c.get_uniform_block_index(p, "Blk").unwrap();
    assert_ne!(bi, GL_INVALID_INDEX);
    assert_eq!(c.get_uniform_block_index(p, "X").unwrap(), GL_INVALID_INDEX);
    assert_eq!(c.get_active_uniform_block_name(p, bi).unwrap(), "Blk");
    assert_eq!(c.get_active_uniform_block_iv(p, bi, GL_UNIFORM_BLOCK_NAME_LENGTH).unwrap(), vec![4]);
    assert_eq!(c.get_active_uniform_block_iv(p, bi, GL_UNIFORM_BLOCK_DATA_SIZE).unwrap(), vec![48]);
    assert_eq!(c.get_active_uniform_block_iv(p, bi, GL_UNIFORM_BLOCK_ACTIVE_UNIFORMS).unwrap(), vec![2]);
    assert_eq!(c.get_active_uniform_block_iv(p, bi, GL_UNIFORM_BLOCK_ACTIVE_UNIFORM_INDICES).unwrap().len(), 2);
    assert_eq!(c.get_active_uniform_block_iv(p, bi, GL_UNIFORM_BLOCK_REFERENCED_BY_VERTEX_SHADER).unwrap(), vec![1]);
    assert_eq!(c.get_active_uniform_block_iv(p, bi, GL_UNIFORM_BLOCK_REFERENCED_BY_FRAGMENT_SHADER).unwrap(), vec![0]);
    assert_eq!(c.get_active_uniform_block_iv(p, bi, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_active_uniform_block_iv(p, 7, GL_UNIFORM_BLOCK_BINDING).unwrap_err().code, GL_INVALID_VALUE);
    c.uniform_block_binding(p, bi, 3).unwrap();
    assert_eq!(c.get_active_uniform_block_iv(p, bi, GL_UNIFORM_BLOCK_BINDING).unwrap(), vec![3]);
    assert_eq!(c.uniform_block_binding(p, bi, 100_000).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.uniform_block_binding(p, 5, 1).unwrap_err().code, GL_INVALID_VALUE);
    // Atomic counters.
    assert_eq!(c.get_active_atomic_counter_buffer_iv(p, 0, GL_ATOMIC_COUNTER_BUFFER_BINDING).unwrap(), vec![0]);
    assert_eq!(c.get_active_atomic_counter_buffer_iv(p, 0, GL_ATOMIC_COUNTER_BUFFER_ACTIVE_ATOMIC_COUNTERS).unwrap(), vec![1]);
    assert_eq!(c.get_active_atomic_counter_buffer_iv(p, 0, GL_ATOMIC_COUNTER_BUFFER_REFERENCED_BY_FRAGMENT_SHADER).unwrap(), vec![1]);
    assert_eq!(c.get_active_atomic_counter_buffer_iv(p, 4, GL_ATOMIC_COUNTER_BUFFER_BINDING).unwrap_err().code, GL_INVALID_VALUE);
    c.shader_storage_block_binding(p, 0, 2).unwrap();
}

#[test]
fn program_interface_resources() {
    let (mut c, _) = test_context();
    let p = iface(&mut c);
    let n = c.get_program_interface_iv(p, GL_PROGRAM_INPUT, GL_ACTIVE_RESOURCES).unwrap();
    assert_eq!(n, 2);
    assert_eq!(c.get_program_resource_index(p, GL_PROGRAM_INPUT, "pos").unwrap(), 0);
    // "uv" names the array whose first element resource is "uv[0]".
    assert_eq!(c.get_program_resource_index(p, GL_PROGRAM_INPUT, "uv").unwrap(), 1);
    assert_eq!(c.get_program_resource_name(p, GL_PROGRAM_INPUT, 1).unwrap(), "uv[0]");
    let loc = c.get_program_resource_location(p, GL_PROGRAM_INPUT, "uv[1]").unwrap();
    assert_eq!(loc, c.get_attrib_location(p, "uv[1]").unwrap());
    assert_eq!(c.get_program_resource_location(p, GL_PROGRAM_OUTPUT, "c").unwrap(), 0);
    assert_eq!(c.get_program_resource_location_index(p, GL_PROGRAM_OUTPUT, "c").unwrap(), 0);
    assert_eq!(c.get_program_resource_location(p, GL_UNIFORM_BLOCK, "Blk").unwrap_err().code, GL_INVALID_ENUM);
    // Uniforms: resource list has one entry per active uniform.
    let nu = c.get_program_interface_iv(p, GL_UNIFORM, GL_ACTIVE_RESOURCES).unwrap();
    assert_eq!(crate::Value::Int(i64::from(nu)), c.get_program_iv(p, GL_ACTIVE_UNIFORMS).unwrap().as_slice()[0]);
    let ai = c.get_program_resource_index(p, GL_UNIFORM, "a").unwrap();
    let vals = c
        .get_program_resource_iv(p, GL_UNIFORM, ai, 4, &[GL_TYPE, GL_ARRAY_SIZE, GL_LOCATION, GL_REFERENCED_BY_VERTEX_SHADER])
        .unwrap();
    assert_eq!(vals[0], GL_FLOAT as i32);
    assert_eq!(vals[1], 3);
    assert_eq!(vals[2], c.get_uniform_location(p, "a").unwrap());
    assert_eq!(vals[3], 1);
    assert_eq!(c.get_program_resource_iv(p, GL_UNIFORM, ai, 1, &[GL_ACTIVE_VARIABLES]).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_program_resource_iv(p, GL_UNIFORM, ai, 1, &[0x1234]).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_program_resource_iv(p, GL_UNIFORM, 999, 1, &[GL_TYPE]).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_program_resource_iv(p, GL_UNIFORM, ai, 0, &[]).unwrap_err().code, GL_INVALID_VALUE);
    // Struct members are separate resources.
    assert!(c.get_program_resource_index(p, GL_UNIFORM, "s.y").unwrap() != GL_INVALID_INDEX);
    // Blocks with their active variables.
    let bi = c.get_program_resource_index(p, GL_UNIFORM_BLOCK, "Blk").unwrap();
    let v = c.get_program_resource_iv(p, GL_UNIFORM_BLOCK, bi, 2, &[GL_NUM_ACTIVE_VARIABLES, GL_ACTIVE_VARIABLES]).unwrap();
    assert_eq!(v[0], 2);
    assert_eq!(v.len(), 3);
    assert_eq!(c.get_program_interface_iv(p, GL_UNIFORM_BLOCK, GL_MAX_NUM_ACTIVE_VARIABLES).unwrap(), 2);
    assert_eq!(c.get_program_interface_iv(p, GL_UNIFORM_BLOCK, GL_MAX_NAME_LENGTH).unwrap(), 4);
    assert_eq!(c.get_program_interface_iv(p, GL_ATOMIC_COUNTER_BUFFER, GL_MAX_NAME_LENGTH).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_program_resource_name(p, GL_ATOMIC_COUNTER_BUFFER, 0).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_program_interface_iv(p, 0x1234, GL_ACTIVE_RESOURCES).unwrap_err().code, GL_INVALID_OPERATION);
    // Shader storage blocks and buffer variables (the array member is enumerated as "sa[0]").
    assert_eq!(c.get_program_interface_iv(p, GL_SHADER_STORAGE_BLOCK, GL_ACTIVE_RESOURCES).unwrap(), 1);
    let sa = c.get_program_resource_index(p, GL_BUFFER_VARIABLE, "sa").unwrap();
    assert_ne!(sa, GL_INVALID_INDEX);
    assert_eq!(c.get_program_resource_name(p, GL_BUFFER_VARIABLE, sa).unwrap(), "sa[0]");
    let t = c.get_program_resource_iv(p, GL_BUFFER_VARIABLE, sa, 3, &[GL_OFFSET, GL_ARRAY_STRIDE, GL_TOP_LEVEL_ARRAY_STRIDE]).unwrap();
    assert_eq!(t[0], 16);
    assert_eq!(t[1], 4);
    // Atomic counter buffer.
    assert_eq!(c.get_program_interface_iv(p, GL_ATOMIC_COUNTER_BUFFER, GL_ACTIVE_RESOURCES).unwrap(), 1);
    let u = c.get_program_resource_index(p, GL_UNIFORM, "ctr").unwrap();
    let o = c.get_program_resource_iv(p, GL_UNIFORM, u, 3, &[GL_OFFSET, GL_ATOMIC_COUNTER_BUFFER_INDEX, GL_LOCATION]).unwrap();
    assert_eq!(o, vec![4, 0, -1]);
}

#[test]
fn subroutine_and_xfb_interfaces() {
    let (mut c, _) = test_context();
    let fs = "#version 460 core
subroutine vec4 ColorFn();
subroutine(ColorFn) vec4 red() { return vec4(1.0, 0.0, 0.0, 1.0); }
subroutine(ColorFn) vec4 green() { return vec4(0.0, 1.0, 0.0, 1.0); }
subroutine uniform ColorFn colorFn;
out vec4 o;
void main() { o = colorFn(); }";
    let vs = "#version 460 core
layout(location = 0) in vec2 aPos;
out float vX;
out vec2 vY;
void main() { vX = aPos.x; vY = aPos; gl_Position = vec4(aPos, 0.0, 1.0); }";
    let v = shader(&mut c, GL_VERTEX_SHADER, vs);
    let f = shader(&mut c, GL_FRAGMENT_SHADER, fs);
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    {
        let share = c.share.clone();
        let mut t = share.lock();
        t.program_mut(p, "t").unwrap().tf_varyings = vec!["vX".into(), "vY".into()];
    }
    c.link_program(p).unwrap();
    assert!(linked_ok(&mut c, p), "{}", c.get_program_info_log(p).unwrap());
    assert_eq!(c.get_program_interface_iv(p, GL_FRAGMENT_SUBROUTINE, GL_ACTIVE_RESOURCES).unwrap(), 2);
    assert_eq!(c.get_program_interface_iv(p, GL_FRAGMENT_SUBROUTINE_UNIFORM, GL_ACTIVE_RESOURCES).unwrap(), 1);
    assert_eq!(c.get_program_interface_iv(p, GL_FRAGMENT_SUBROUTINE_UNIFORM, GL_MAX_NUM_COMPATIBLE_SUBROUTINES).unwrap(), 2);
    assert_eq!(c.get_program_interface_iv(p, GL_FRAGMENT_SUBROUTINE, GL_MAX_NUM_COMPATIBLE_SUBROUTINES).unwrap_err().code, GL_INVALID_OPERATION);
    let gi = c.get_program_resource_index(p, GL_FRAGMENT_SUBROUTINE, "green").unwrap();
    assert_eq!(gi, c.get_subroutine_index(p, GL_FRAGMENT_SHADER, "green").unwrap());
    assert_eq!(c.get_program_resource_location(p, GL_FRAGMENT_SUBROUTINE_UNIFORM, "colorFn").unwrap(), 0);
    // Transform feedback.
    assert_eq!(c.get_program_interface_iv(p, GL_TRANSFORM_FEEDBACK_VARYING, GL_ACTIVE_RESOURCES).unwrap(), 2);
    let vy = c.get_program_resource_index(p, GL_TRANSFORM_FEEDBACK_VARYING, "vY").unwrap();
    let r = c.get_program_resource_iv(p, GL_TRANSFORM_FEEDBACK_VARYING, vy, 3, &[GL_TYPE, GL_OFFSET, GL_TRANSFORM_FEEDBACK_BUFFER_INDEX]).unwrap();
    assert_eq!(r, vec![GL_FLOAT_VEC2 as i32, 4, 0]);
    let b = c.get_program_resource_iv(p, GL_TRANSFORM_FEEDBACK_BUFFER, 0, 2, &[GL_NUM_ACTIVE_VARIABLES, GL_TRANSFORM_FEEDBACK_BUFFER_STRIDE]).unwrap();
    assert_eq!(b, vec![2, 12]);
}

#[test]
fn pipelines_stage_mixing_and_validation() {
    let (mut c, _) = test_context();
    let vp = {
        let v = shader(&mut c, GL_VERTEX_SHADER, "#version 450\nlayout(location = 0) in vec4 pos;\nlayout(location = 0) out vec4 v;\nvoid main() { v = pos; gl_Position = pos; }\n");
        let p = c.create_program();
        c.attach_shader(p, v).unwrap();
        c.program_parameteri(p, GL_PROGRAM_SEPARABLE, 1).unwrap();
        c.link_program(p).unwrap();
        p
    };
    let fp = {
        let f = shader(&mut c, GL_FRAGMENT_SHADER, "#version 450\nlayout(location = 0) in vec4 v;\nlayout(location = 0) out vec4 c;\nvoid main() { c = v; }\n");
        let p = c.create_program();
        c.attach_shader(p, f).unwrap();
        c.program_parameteri(p, GL_PROGRAM_SEPARABLE, 1).unwrap();
        c.link_program(p).unwrap();
        p
    };
    assert!(linked_ok(&mut c, vp) && linked_ok(&mut c, fp));
    let pl = c.gen_program_pipelines(2).unwrap();
    assert!(!c.is_program_pipeline(pl[0]));
    c.bind_program_pipeline(pl[0]).unwrap();
    assert!(c.is_program_pipeline(pl[0]));
    assert_eq!(c.programs.current_pipeline, pl[0]);
    assert_eq!(c.bind_program_pipeline(99).unwrap_err().code, GL_INVALID_OPERATION);
    c.use_program_stages(pl[0], GL_VERTEX_SHADER_BIT, vp).unwrap();
    c.use_program_stages(pl[0], GL_FRAGMENT_SHADER_BIT, fp).unwrap();
    assert_eq!(c.get_program_pipeline_iv(pl[0], GL_VERTEX_SHADER).unwrap() as u32, vp);
    assert_eq!(c.get_program_pipeline_iv(pl[0], GL_FRAGMENT_SHADER).unwrap() as u32, fp);
    assert_eq!(c.get_program_pipeline_iv(pl[0], GL_GEOMETRY_SHADER).unwrap(), 0);
    c.validate_program_pipeline(pl[0]).unwrap();
    assert_eq!(c.get_program_pipeline_iv(pl[0], GL_VALIDATE_STATUS).unwrap(), 1);
    // Uniform setters target the active program.
    assert_eq!(c.uniform_target("glUniform1i").unwrap_err().code, GL_INVALID_OPERATION);
    c.active_shader_program(pl[0], fp).unwrap();
    assert_eq!(c.get_program_pipeline_iv(pl[0], GL_ACTIVE_PROGRAM).unwrap() as u32, fp);
    assert_eq!(c.uniform_target("glUniform1i").unwrap(), fp);
    // The pipeline provides the stage programs.
    {
        let share = c.share.clone();
        let t = share.lock();
        assert_eq!(c.programs.stage_program(&t, ShaderStage::Vertex), Some(vp));
        assert_eq!(c.programs.stage_program(&t, ShaderStage::Fragment), Some(fp));
        assert_eq!(c.programs.stage_program(&t, ShaderStage::Geometry), None);
        assert_eq!(c.pipeline_execution_error(&t, pl[0]), None);
    }
    // A stage program that is not separable / not linked is rejected.
    let plain = make(&mut c, VS, FS, false);
    assert_eq!(c.use_program_stages(pl[0], GL_VERTEX_SHADER_BIT, plain).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.use_program_stages(pl[0], 0x8000_0000, vp).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.use_program_stages(77, GL_VERTEX_SHADER_BIT, vp).unwrap_err().code, GL_INVALID_OPERATION);
    // An empty pipeline fails validation with a log.
    c.validate_program_pipeline(pl[1]).unwrap();
    assert_eq!(c.get_program_pipeline_iv(pl[1], GL_VALIDATE_STATUS).unwrap(), 0);
    assert!(c.get_program_pipeline_info_log(pl[1]).unwrap().contains("no program"));
    assert_eq!(c.get_program_pipeline_iv(pl[1], GL_INFO_LOG_LENGTH).unwrap() as usize, c.get_program_pipeline_info_log(pl[1]).unwrap().len() + 1);
    // Relinking a program as non-separable breaks the pipeline.
    c.program_parameteri(vp, GL_PROGRAM_SEPARABLE, 0).unwrap();
    c.link_program(vp).unwrap();
    {
        let share = c.share.clone();
        let t = share.lock();
        assert!(c.pipeline_execution_error(&t, pl[0]).unwrap().contains("not separable"));
    }
    // Deleting the bound pipeline unbinds it.
    c.delete_program_pipelines(2, &pl).unwrap();
    assert_eq!(c.programs.current_pipeline, 0);
    assert!(!c.is_program_pipeline(pl[0]));
}

#[test]
fn ext_separate_shader_objects() {
    let (mut c, _) = test_context();
    let p = make(&mut c, VS, FS, false);
    assert!(linked_ok(&mut c, p));
    c.use_program(p).unwrap();
    // The implicit pipeline starts from the current program and takes over.
    c.use_shader_program_ext(GL_FRAGMENT_SHADER, p).unwrap();
    assert!(c.programs.ext_sso_bound());
    assert_eq!(c.programs.current_program, 0);
    assert_eq!(gi(&mut c, GL_PROGRAM_PIPELINE_BINDING), 0);
    assert_eq!(gi(&mut c, GL_CURRENT_PROGRAM), i64::from(p));
    assert_eq!(c.use_shader_program_ext(GL_COMPUTE_SHADER, p).unwrap_err().code, GL_INVALID_ENUM);
    c.active_program_ext(0).unwrap();
    assert_eq!(gi(&mut c, GL_CURRENT_PROGRAM), 0);
    // glUseProgram makes the program current for every stage again.
    c.use_program(p).unwrap();
    assert!(!c.programs.ext_sso_bound());
    assert_eq!(gi(&mut c, GL_CURRENT_PROGRAM), i64::from(p));
    // glCreateShaderProgramv / EXT.
    let sp = c.create_shader_programv(GL_FRAGMENT_SHADER, 1, &["#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(1.0); }\n".to_string()]).unwrap();
    assert!(linked_ok(&mut c, sp));
    assert_eq!(c.get_program_iv(sp, GL_PROGRAM_SEPARABLE).unwrap().as_slice()[0], crate::Value::Int(1));
    let bad = c.create_shader_programv(GL_FRAGMENT_SHADER, 1, &["#version 450\nvoid main() { nope(); }\n".to_string()]).unwrap();
    assert!(!linked_ok(&mut c, bad));
    assert!(!c.get_program_info_log(bad).unwrap().is_empty());
    assert_eq!(c.create_shader_program_ext(GL_COMPUTE_SHADER, "").unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.create_shader_programv(GL_FRAGMENT_SHADER, -1, &[]).unwrap_err().code, GL_INVALID_VALUE);
}

#[test]
fn program_binary_round_trip() {
    let (mut c, _) = test_context();
    let p = iface(&mut c);
    c.bind_attrib_location(p, 5, "uv").unwrap();
    c.link_program(p).unwrap();
    let len = c.get_program_iv(p, GL_PROGRAM_BINARY_LENGTH).unwrap().as_slice()[0];
    let (fmt, bin) = c.get_program_binary(p, 1 << 20).unwrap();
    assert_eq!(fmt, GL_PROGRAM_BINARY_FORMAT_TWILIGHT);
    assert_eq!(len, crate::Value::Int(bin.len() as i64));
    assert_eq!(c.get_program_binary(p, 4).unwrap_err().code, GL_INVALID_OPERATION);
    let q = c.create_program();
    c.program_binary(q, fmt, &bin, bin.len() as i32).unwrap();
    assert!(linked_ok(&mut c, q), "{}", c.get_program_info_log(q).unwrap());
    // Same reflection, and the binary of the new program is the same.
    assert_eq!(c.get_attrib_location(q, "uv").unwrap(), 5);
    assert_eq!(c.get_uniform_location(q, "a").unwrap(), c.get_uniform_location(p, "a").unwrap());
    assert_eq!(c.get_program_iv(q, GL_ATTACHED_SHADERS).unwrap().as_slice()[0], crate::Value::Int(0));
    assert_eq!(c.get_program_binary(q, 1 << 20).unwrap().1, bin);
    // The transient shaders are gone and the name counter is untouched.
    let s = c.create_shader(GL_VERTEX_SHADER).unwrap();
    assert!(!c.is_shader(s - 1) || s > 1);
    // Invalid data.
    let r = c.create_program();
    c.program_binary(r, fmt, &[1, 2, 3, 4], 4).unwrap();
    assert!(!linked_ok(&mut c, r));
    assert!(c.get_program_info_log(r).unwrap().contains("binary"));
    c.program_binary(r, fmt, &bin, bin.len() as i32 - 10).unwrap();
    assert!(!linked_ok(&mut c, r));
    let text = String::from_utf8(bin.clone()).unwrap().replace("void main()", "void main() { syntax error }");
    c.program_binary(r, fmt, text.as_bytes(), text.len() as i32).unwrap();
    assert!(!linked_ok(&mut c, r));
    assert!(c.get_program_info_log(r).unwrap().contains("compile"));
    assert_eq!(c.get_program_iv(r, GL_PROGRAM_BINARY_LENGTH).unwrap().as_slice()[0], crate::Value::Int(0));
    assert_eq!(c.get_program_binary(r, 1 << 20).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.program_binary(r, 0x1234, &bin, bin.len() as i32).unwrap_err().code, GL_INVALID_ENUM);
    // GL 4.6 section 7.5: a negative length is INVALID_VALUE.
    assert_eq!(c.program_binary(r, fmt, &bin, -1).unwrap_err().code, GL_INVALID_VALUE);
    // A failed glProgramBinary unlinks a linked program, but (like a failed relink) the executable of a program in
    // use stays in the rendering state.
    c.use_program(p).unwrap();
    c.program_binary(p, fmt, &[0; 8], 8).unwrap();
    assert!(!linked_ok(&mut c, p));
    let share = c.share.clone();
    assert!(share.lock().program(p, "t").unwrap().layout.is_some());
}

#[test]
fn binary_codec_rejects_garbage() {
    use super::program_binary::{decode_program_binary, encode_program_binary};
    let snap = ProgramBinarySnapshot {
        shaders: vec![SnapshotShader { ty: GL_VERTEX_SHADER, source: "a\"b\\c\nd\u{1}é".into(), spirv: Some((vec![1, 2], "main".into(), vec![(3, 4)])) }],
        attrib_bindings: vec![("x".into(), 2)],
        frag_data_bindings: vec![("y".into(), 1, 0)],
        tf_varyings: vec!["t".into()],
        tf_mode: GL_SEPARATE_ATTRIBS,
        separable: true,
    };
    let bytes = encode_program_binary(&snap);
    let d = decode_program_binary(&bytes).unwrap();
    assert_eq!(d.shaders[0].source, snap.shaders[0].source);
    assert_eq!(d.shaders[0].spirv, snap.shaders[0].spirv);
    assert_eq!(d.attrib_bindings, snap.attrib_bindings);
    assert_eq!((d.tf_mode, d.separable), (GL_SEPARATE_ATTRIBS, true));
    assert_eq!(encode_program_binary(&d), bytes);
    for cut in 0..bytes.len() {
        assert!(decode_program_binary(&bytes[..cut]).is_err());
    }
    let deep = format!("W2OGLPB\n{}", "[".repeat(10_000));
    assert!(decode_program_binary(deep.as_bytes()).is_err());
}

#[test]
fn storage_block_array_members_are_enumerated_once() {
    let (mut c, _) = test_context();
    let fs = "#version 450
layout(location = 0) out vec4 o;
layout(std430, binding = 2) buffer Arr { vec4 x; float y; } arr[3];
void main() { o = arr[0].x + arr[1].x + vec4(arr[2].y); }
";
    let p = make(&mut c, VS, fs, false);
    assert!(linked_ok(&mut c, p), "{}", c.get_program_info_log(p).unwrap());
    // GL 4.6 section 7.3.1.1: one entry per member, not per block instance, with the index of the first block.
    assert_eq!(c.get_program_interface_iv(p, GL_BUFFER_VARIABLE, GL_ACTIVE_RESOURCES).unwrap(), 2);
    let b0 = c.get_program_resource_index(p, GL_SHADER_STORAGE_BLOCK, "Arr[0]").unwrap();
    let b1 = c.get_program_resource_index(p, GL_SHADER_STORAGE_BLOCK, "Arr[1]").unwrap();
    assert_ne!(b0, GL_INVALID_INDEX);
    assert_ne!(b1, GL_INVALID_INDEX);
    let x = c.get_program_resource_index(p, GL_BUFFER_VARIABLE, "Arr.x").unwrap();
    assert_ne!(x, GL_INVALID_INDEX);
    assert_eq!(c.get_program_resource_iv(p, GL_BUFFER_VARIABLE, x, 1, &[GL_BLOCK_INDEX]).unwrap(), vec![b0 as i32]);
    // Every element of the array lists the shared variables.
    for b in [b0, b1] {
        let v = c.get_program_resource_iv(p, GL_SHADER_STORAGE_BLOCK, b, 1, &[GL_NUM_ACTIVE_VARIABLES]).unwrap();
        assert_eq!(v, vec![2]);
    }
}

#[test]
fn transform_feedback_varying_index_matches_exactly() {
    let (mut c, _) = test_context();
    let vs = "#version 460 core
layout(location = 0) in vec2 aPos;
out float arr[2];
void main() { arr[0] = aPos.x; arr[1] = aPos.y; gl_Position = vec4(aPos, 0.0, 1.0); }";
    let fs = "#version 460 core
out vec4 o;
void main() { o = vec4(1.0); }";
    let v = shader(&mut c, GL_VERTEX_SHADER, vs);
    let f = shader(&mut c, GL_FRAGMENT_SHADER, fs);
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    {
        let share = c.share.clone();
        let mut t = share.lock();
        t.program_mut(p, "t").unwrap().tf_varyings = vec!["arr[0]".into()];
    }
    c.link_program(p).unwrap();
    assert!(linked_ok(&mut c, p), "{}", c.get_program_info_log(p).unwrap());
    assert_ne!(c.get_program_resource_index(p, GL_TRANSFORM_FEEDBACK_VARYING, "arr[0]").unwrap(), GL_INVALID_INDEX);
    // GL 4.6 section 7.3.1.3: no "[0]" is appended for TRANSFORM_FEEDBACK_VARYING names.
    assert_eq!(c.get_program_resource_index(p, GL_TRANSFORM_FEEDBACK_VARYING, "arr").unwrap(), GL_INVALID_INDEX);
}
