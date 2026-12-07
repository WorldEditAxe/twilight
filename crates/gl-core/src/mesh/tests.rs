//! Unit tests of the mesh shader emulation: compile and link of a mesh program, uniform routing, queries.

use crate::context::test_context;
use crate::enums::*;
use crate::programs::uniforms::UniformValues;
use crate::{Context, Value};

const MESH: &str = "#version 450\n#extension GL_EXT_mesh_shader : require\nlayout(local_size_x = 4) in;\nlayout(triangles, max_vertices = 3, max_primitives = 1) out;\nuniform vec4 tint;\nlayout(location = 0) out vec4 color[];\nvoid main() {\n  SetMeshOutputsEXT(3, 1);\n  gl_MeshVerticesEXT[gl_LocalInvocationIndex].gl_Position = vec4(0.0);\n  color[gl_LocalInvocationIndex] = tint;\n  gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);\n}\n";
const FS: &str = "#version 450\nlayout(location = 0) in vec4 color;\nlayout(location = 0) out vec4 c;\nvoid main() { c = color; }\n";

fn shader(c: &mut Context, ty: u32, src: &str) -> u32 {
    let s = c.create_shader(ty).unwrap();
    c.shader_source(s, 1, &[src.to_string()]).unwrap();
    c.compile_shader(s).unwrap();
    s
}

#[test]
fn mesh_program_links_and_reports() {
    let (mut c, _) = test_context();
    let m = shader(&mut c, GL_MESH_SHADER_EXT, MESH);
    assert_eq!(c.get_shader_iv(m, GL_COMPILE_STATUS).unwrap(), 1, "{}", c.get_shader_info_log(m).unwrap());
    assert_eq!(c.get_shader_iv(m, GL_SHADER_TYPE).unwrap() as u32, GL_MESH_SHADER_EXT);
    let f = shader(&mut c, GL_FRAGMENT_SHADER, FS);
    let p = c.create_program();
    c.attach_shader(p, m).unwrap();
    c.attach_shader(p, f).unwrap();
    c.link_program(p).unwrap();
    let ok = c.get_program_iv(p, GL_LINK_STATUS).unwrap().as_slice()[0];
    assert_eq!(ok, Value::Int(1), "{}", c.get_program_info_log(p).unwrap());
    let q = |c: &mut Context, n| c.get_program_iv(p, n).unwrap().as_slice().to_vec();
    assert_eq!(q(&mut c, GL_MESH_VERTICES_OUT_EXT), vec![Value::Int(3)]);
    assert_eq!(q(&mut c, GL_MESH_PRIMITIVES_OUT_EXT), vec![Value::Int(1)]);
    assert_eq!(q(&mut c, GL_MESH_OUTPUT_TYPE_EXT), vec![Value::Int(i64::from(GL_TRIANGLES))]);
    assert_eq!(q(&mut c, GL_MESH_WORK_GROUP_SIZE_EXT), vec![Value::Int(4), Value::Int(1), Value::Int(1)]);
    assert!(c.get_program_iv(p, GL_TASK_WORK_GROUP_SIZE_EXT).is_err());
    // The uniform lives in the mesh shader's internal program and is routed.
    let loc = c.get_uniform_location(p, "tint").unwrap();
    assert!(loc >= 0);
    c.use_program(p).unwrap();
    c.uniform(loc, 1, UniformValues::F32(&[1.0, 2.0, 3.0, 4.0]), 4, "glUniform4fv").unwrap();
    assert_eq!(c.get_uniform(p, loc, "glGetUniformfv").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    // Regular draws with a mesh program are errors; so is a mesh draw without one.
    assert!(c.draw_arrays(GL_TRIANGLES, 0, 3).is_err());
    assert!(c.get(GL_MAX_MESH_OUTPUT_VERTICES_EXT).is_ok());
    assert_eq!(c.get(GL_MAX_MESH_WORK_GROUP_COUNT_EXT).unwrap().len(), 3);
}

#[test]
fn mesh_shader_errors() {
    let (mut c, _) = test_context();
    let no_ext = shader(&mut c, GL_MESH_SHADER_EXT, "#version 450\nvoid main() {}\n");
    assert_eq!(c.get_shader_iv(no_ext, GL_COMPILE_STATUS).unwrap(), 0);
    assert!(c.get_shader_info_log(no_ext).unwrap().contains("require #extension GL_EXT_mesh_shader"));
    let t = shader(&mut c, GL_TASK_SHADER_EXT, "#version 450\n#extension GL_EXT_mesh_shader : require\nlayout(local_size_x = 1) in;\nvoid main() { EmitMeshTasksEXT(1, 1, 1); }\n");
    assert_eq!(c.get_shader_iv(t, GL_COMPILE_STATUS).unwrap(), 1, "{}", c.get_shader_info_log(t).unwrap());
    // A task shader alone does not link.
    let p = c.create_program();
    c.attach_shader(p, t).unwrap();
    c.link_program(p).unwrap();
    assert_eq!(c.get_program_iv(p, GL_LINK_STATUS).unwrap().as_slice()[0], Value::Int(0));
    assert!(c.get_program_info_log(p).unwrap().contains("task shader links only with a mesh shader"));
    assert!(c.draw_mesh_tasks(1, 1, 1).is_err());
}
