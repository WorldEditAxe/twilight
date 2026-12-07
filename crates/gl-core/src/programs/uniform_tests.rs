//! Unit tests of the uniform setters / queries, int64 uniforms and subroutines.

use super::subroutines::*;
use super::uniforms::UniformValues as U;
use crate::context::test_context;
use crate::enums::*;
use crate::types::GLenum;
use crate::Context;

const VS: &str = "#version 450\nlayout(location = 0) in vec4 pos;\nvoid main() { gl_Position = pos; }\n";

fn shader(c: &mut Context, ty: GLenum, src: &str) -> u32 {
    let s = c.create_shader(ty).unwrap();
    c.shader_source(s, 1, &[src.to_string()]).unwrap();
    c.compile_shader(s).unwrap();
    s
}

fn link(c: &mut Context, vs: &str, fs: &str) -> u32 {
    let v = shader(c, GL_VERTEX_SHADER, vs);
    let f = shader(c, GL_FRAGMENT_SHADER, fs);
    let p = c.create_program();
    c.attach_shader(p, v).unwrap();
    c.attach_shader(p, f).unwrap();
    c.link_program(p).unwrap();
    let ok = c.get_program_iv(p, GL_LINK_STATUS).unwrap().as_slice()[0] == crate::Value::Int(1);
    assert!(ok, "{}", c.get_program_info_log(p).unwrap());
    p
}

fn loc(c: &Context, p: u32, name: &str) -> i32 {
    let share = c.share.clone();
    let t = share.lock();
    t.program(p, "t").unwrap().uniform_location_names.get(name).copied().unwrap_or_else(|| panic!("no uniform {name}")) as i32
}

fn version(c: &Context, p: u32) -> u64 {
    let share = c.share.clone();
    let t = share.lock();
    t.program(p, "t").unwrap().uniform_version
}

const FS: &str = "#version 450
uniform float f;
uniform vec2 v2;
uniform vec3 v3;
uniform vec4 v4;
uniform ivec4 iv4;
uniform uvec2 uv2;
uniform bool b;
uniform bvec2 b2;
uniform bvec4 b4;
uniform mat3 m3;
uniform mat2x4 m24;
uniform float arr[3];
uniform vec2 varr[2];
uniform sampler2D tex;
uniform sampler2D texs[2];
layout(location = 0) out vec4 c;
void main() {
  float s = f + v2.x + v3.y + v4.w + float(iv4.w) + float(uv2.x) + (b ? 1.0 : 0.0) + (b2.y ? 1.0 : 0.0) + m3[1][1] + m24[1][3];
  s += b4.x ? 1.0 : 0.0;
  s += arr[0] + arr[1] + arr[2] + varr[0].x + varr[1].y;
  c = texture(tex, vec2(s)) + texture(texs[0], vec2(0.0)) + texture(texs[1], vec2(1.0));
}
";

fn setup() -> (Context, u32) {
    let (mut c, _) = test_context();
    let p = link(&mut c, VS, FS);
    c.use_program(p).unwrap();
    (c, p)
}

fn fv(c: &mut Context, p: u32, name: &str) -> Vec<f32> {
    let l = loc(c, p, name);
    c.get_uniform_fv(p, l).unwrap()
}

fn iv(c: &mut Context, p: u32, name: &str) -> Vec<i32> {
    let l = loc(c, p, name);
    c.get_uniform_iv(p, l).unwrap()
}

#[test]
fn scalar_and_vector_round_trip() {
    let (mut c, p) = setup();
    let v0 = version(&c, p);
    let l = loc(&c, p, "f");
    c.uniform(l, 1, U::F32(&[1.5]), 1, "glUniform1f").unwrap();
    assert!(version(&c, p) > v0);
    assert_eq!(fv(&mut c, p, "f"), vec![1.5]);
    let l = loc(&c, p, "v2");
    c.uniform(l, 1, U::F32(&[1.0, 2.0]), 2, "glUniform2f").unwrap();
    assert_eq!(fv(&mut c, p, "v2"), vec![1.0, 2.0]);
    let l = loc(&c, p, "v3");
    c.uniform(l, 1, U::F32(&[1.0, 2.0, 3.0]), 3, "glUniform3fv").unwrap();
    assert_eq!(fv(&mut c, p, "v3"), vec![1.0, 2.0, 3.0]);
    let l = loc(&c, p, "iv4");
    c.uniform(l, 1, U::I32(&[-1, 2, -3, 4]), 4, "glUniform4i").unwrap();
    assert_eq!(iv(&mut c, p, "iv4"), vec![-1, 2, -3, 4]);
    let l = loc(&c, p, "uv2");
    c.uniform(l, 1, U::U32(&[7, u32::MAX]), 2, "glUniform2ui").unwrap();
    let u = c.get_uniform_uiv(p, l).unwrap();
    assert_eq!(u, vec![7, u32::MAX]);
    // Float queries of an integer uniform.
    assert_eq!(c.get_uniform_fv(p, l).unwrap(), vec![7.0, u32::MAX as f32]);
}

#[test]
fn uniform_f32x4_fast_path_preserves_float_and_bool_vectors() {
    let (mut c, p) = setup();
    let lv = loc(&c, p, "v4");
    assert!(c.uniform_f32x4(lv, [1.0, 2.0, 3.0, 4.0], "glUniform4f").is_ok());
    assert!(!c.draw.single_plan_uniforms_dirty);
    assert_eq!(fv(&mut c, p, "v4"), vec![1.0, 2.0, 3.0, 4.0]);
    let lb = loc(&c, p, "b4");
    c.uniform_f32x4(lb, [0.0, 1.0, f32::NAN, -2.0], "glUniform4f").unwrap();
    assert_eq!(c.get_uniform_iv(p, lb).unwrap(), vec![0, 1, 0, 1]);
    let li = loc(&c, p, "iv4");
    assert_eq!(c.uniform_f32x4(li, [1.0; 4], "glUniform4f").unwrap_err().code, GL_INVALID_OPERATION);
    c.uniform_f32x4(-1, [1.0; 4], "glUniform4f").unwrap();
    assert_eq!(c.uniform_f32x4(9999, [1.0; 4], "glUniform4f").unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn type_checking() {
    let (mut c, p) = setup();
    let lf = loc(&c, p, "f");
    let l2 = loc(&c, p, "v2");
    let li = loc(&c, p, "iv4");
    let lm = loc(&c, p, "m3");
    // Wrong base type or component count.
    assert_eq!(c.uniform(lf, 1, U::I32(&[1]), 1, "glUniform1i").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform(lf, 1, U::F64(&[1.0]), 1, "glUniform1d").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform(l2, 1, U::F32(&[1.0, 2.0, 3.0]), 3, "glUniform3f").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform(li, 1, U::U32(&[1, 2, 3, 4]), 4, "glUniform4ui").unwrap_err().code, GL_INVALID_OPERATION);
    // A matrix with the vector entry points.
    assert_eq!(c.uniform(lm, 1, U::F32(&[1.0; 9]), 9, "glUniform1fv").unwrap_err().code, GL_INVALID_OPERATION);
    // Not enough values.
    assert_eq!(c.uniform(l2, 1, U::F32(&[1.0]), 2, "glUniform2fv").unwrap_err().code, GL_INVALID_VALUE);
    // Negative count, count > 1 for a non-array.
    assert_eq!(c.uniform(lf, -1, U::F32(&[]), 1, "glUniform1fv").unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.uniform(lf, 2, U::F32(&[1.0, 2.0]), 1, "glUniform1fv").unwrap_err().code, GL_INVALID_OPERATION);
    // Location -1 is ignored; other invalid locations are errors.
    c.uniform(-1, 1, U::F32(&[1.0]), 1, "glUniform1f").unwrap();
    assert_eq!(c.uniform(9999, 1, U::F32(&[1.0]), 1, "glUniform1f").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform(-2, 1, U::F32(&[1.0]), 1, "glUniform1f").unwrap_err().code, GL_INVALID_OPERATION);
    // Nothing was written by the failures.
    assert_eq!(fv(&mut c, p, "f"), vec![0.0]);
}

#[test]
fn bool_conversions() {
    let (mut c, p) = setup();
    let lb = loc(&c, p, "b");
    let lb2 = loc(&c, p, "b2");
    c.uniform(lb, 1, U::F32(&[0.5]), 1, "glUniform1f").unwrap();
    assert_eq!(c.get_uniform_iv(p, lb).unwrap(), vec![1]);
    c.uniform(lb, 1, U::I32(&[0]), 1, "glUniform1i").unwrap();
    assert_eq!(c.get_uniform_iv(p, lb).unwrap(), vec![0]);
    c.uniform(lb, 1, U::U32(&[9]), 1, "glUniform1ui").unwrap();
    assert_eq!(c.get_uniform_uiv(p, lb).unwrap(), vec![1]);
    c.uniform(lb2, 1, U::I32(&[3, 0]), 2, "glUniform2i").unwrap();
    assert_eq!(c.get_uniform_iv(p, lb2).unwrap(), vec![1, 0]);
    c.uniform(lb2, 1, U::F32(&[0.0, f32::NAN]), 2, "glUniform2f").unwrap();
    assert_eq!(c.get_uniform_iv(p, lb2).unwrap(), vec![0, 0]);
    // Doubles are not accepted for bool uniforms.
    assert_eq!(c.uniform(lb, 1, U::F64(&[1.0]), 1, "glUniform1d").unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn arrays_partial_updates_and_counts() {
    let (mut c, p) = setup();
    let la = loc(&c, p, "arr");
    let la1 = loc(&c, p, "arr[1]");
    c.uniform(la, 3, U::F32(&[1.0, 2.0, 3.0]), 1, "glUniform1fv").unwrap();
    assert_eq!(fv(&mut c, p, "arr[0]"), vec![1.0]);
    assert_eq!(fv(&mut c, p, "arr[2]"), vec![3.0]);
    // Starting at element 1 with more values than elements left: only the rest is written.
    c.uniform(la1, 5, U::F32(&[10.0, 20.0, 30.0, 40.0, 50.0]), 1, "glUniform1fv").unwrap();
    assert_eq!(fv(&mut c, p, "arr[0]"), vec![1.0]);
    assert_eq!(fv(&mut c, p, "arr[1]"), vec![10.0]);
    assert_eq!(fv(&mut c, p, "arr[2]"), vec![20.0]);
    // Fewer elements than the array.
    c.uniform(la, 1, U::F32(&[7.0]), 1, "glUniform1fv").unwrap();
    assert_eq!(fv(&mut c, p, "arr[0]"), vec![7.0]);
    assert_eq!(fv(&mut c, p, "arr[1]"), vec![10.0]);
    // An array of vectors.
    let lv = loc(&c, p, "varr");
    c.uniform(lv, 2, U::F32(&[1.0, 2.0, 3.0, 4.0]), 2, "glUniform2fv").unwrap();
    assert_eq!(fv(&mut c, p, "varr[0]"), vec![1.0, 2.0]);
    assert_eq!(fv(&mut c, p, "varr[1]"), vec![3.0, 4.0]);
    // Zero elements is fine.
    c.uniform(la, 0, U::F32(&[]), 1, "glUniform1fv").unwrap();
}

#[test]
fn matrices_and_transpose() {
    let (mut c, p) = setup();
    let lm = loc(&c, p, "m3");
    let cm: Vec<f32> = (1..=9).map(|x| x as f32).collect();
    c.uniform_matrix(lm, 1, false, 3, 3, U::F32(&cm), "glUniformMatrix3fv").unwrap();
    assert_eq!(c.get_uniform_fv(p, lm).unwrap(), cm);
    c.uniform_matrix(lm, 1, true, 3, 3, U::F32(&cm), "glUniformMatrix3fv").unwrap();
    assert_eq!(c.get_uniform_fv(p, lm).unwrap(), vec![1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 9.0]);
    // mat2x4: 2 columns of 4 rows (glUniformMatrix2x4fv).
    let l24 = loc(&c, p, "m24");
    let m: Vec<f32> = (1..=8).map(|x| x as f32).collect();
    c.uniform_matrix(l24, 1, false, 2, 4, U::F32(&m), "glUniformMatrix2x4fv").unwrap();
    assert_eq!(c.get_uniform_fv(p, l24).unwrap(), m);
    c.uniform_matrix(l24, 1, true, 2, 4, U::F32(&m), "glUniformMatrix2x4fv").unwrap();
    assert_eq!(c.get_uniform_fv(p, l24).unwrap(), vec![1.0, 3.0, 5.0, 7.0, 2.0, 4.0, 6.0, 8.0]);
    // Mismatches: shape, double precision, non-matrix.
    assert_eq!(c.uniform_matrix(lm, 1, false, 4, 4, U::F32(&[0.0; 16]), "glUniformMatrix4fv").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform_matrix(l24, 1, false, 4, 2, U::F32(&[0.0; 8]), "glUniformMatrix4x2fv").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform_matrix(lm, 1, false, 3, 3, U::F64(&[0.0; 9]), "glUniformMatrix3dv").unwrap_err().code, GL_INVALID_OPERATION);
    let lf = loc(&c, p, "f");
    assert_eq!(c.uniform_matrix(lf, 1, false, 2, 2, U::F32(&[0.0; 4]), "glUniformMatrix2fv").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform_matrix(lm, 1, false, 3, 3, U::F32(&[0.0; 4]), "glUniformMatrix3fv").unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.uniform_matrix(lm, 2, false, 3, 3, U::F32(&[0.0; 18]), "glUniformMatrix3fv").unwrap_err().code, GL_INVALID_OPERATION);
}

#[test]
fn sampler_units() {
    let (mut c, p) = setup();
    let lt = loc(&c, p, "tex");
    assert_eq!(c.get_uniform_iv(p, lt).unwrap(), vec![0]);
    c.uniform(lt, 1, U::I32(&[3]), 1, "glUniform1i").unwrap();
    assert_eq!(c.get_uniform_iv(p, lt).unwrap(), vec![3]);
    // Out of range units change nothing.
    assert_eq!(c.uniform(lt, 1, U::I32(&[crate::textures::MAX_TEXTURE_UNITS as i32]), 1, "glUniform1i").unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.uniform(lt, 1, U::I32(&[-1]), 1, "glUniform1i").unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_uniform_iv(p, lt).unwrap(), vec![3]);
    // Only glUniform1i(v).
    assert_eq!(c.uniform(lt, 1, U::F32(&[1.0]), 1, "glUniform1f").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform(lt, 1, U::U32(&[1]), 1, "glUniform1ui").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform(lt, 1, U::I32(&[1, 2]), 2, "glUniform2i").unwrap_err().code, GL_INVALID_OPERATION);
    // Sampler arrays.
    let ls = loc(&c, p, "texs");
    c.uniform(ls, 2, U::I32(&[5, 6]), 1, "glUniform1iv").unwrap();
    assert_eq!(iv(&mut c, p, "texs[0]"), vec![5]);
    assert_eq!(iv(&mut c, p, "texs[1]"), vec![6]);
    let l1 = loc(&c, p, "texs[1]");
    c.uniform(l1, 1, U::I32(&[9]), 1, "glUniform1i").unwrap();
    assert_eq!(iv(&mut c, p, "texs[0]"), vec![5]);
    assert_eq!(iv(&mut c, p, "texs[1]"), vec![9]);
    // The unit lives in the layout (what the draw path reads).
    let share = c.share.clone();
    let t = share.lock();
    let layout = t.program(p, "t").unwrap().layout.as_ref().unwrap();
    assert!(layout.samplers.iter().any(|s| s.unit == 3));
    assert!(layout.samplers.iter().any(|s| s.unit == 9));
}

/// Whether the current units of program `fs` (linked with `VS`) put samplers of different types on one unit.
fn conflicts(fs: &str) -> bool {
    let (mut c, _adapter) = test_context();
    let p = link(&mut c, VS, fs);
    let share = c.share.clone();
    let t = share.lock();
    super::pipelines::sampler_unit_conflict(&t, &[p]).is_some()
}

#[test]
fn sampler_types_on_one_unit() {
    // GL 4.6 section 11.1.3.11: shadow and non-shadow, or float and integer samplers of one target, are different
    // types; samplers of one type may share a unit.
    let both = |a: &str, b: &str, call_b: &str| {
        format!("#version 450\nuniform {a} s0;\nuniform {b} s1;\nout vec4 o;\nvoid main() {{ o = texture(s0, vec2(0.0)) + {call_b}; }}\n")
    };
    assert!(!conflicts(&both("sampler2D", "sampler2D", "texture(s1, vec2(0.5))")));
    assert!(conflicts(&both("sampler2D", "sampler2DShadow", "vec4(texture(s1, vec3(0.5)))")));
    assert!(conflicts(&both("sampler2D", "isampler2D", "vec4(texture(s1, vec2(0.5)))")));
    assert!(conflicts(&both("sampler2D", "usampler2D", "vec4(texture(s1, vec2(0.5)))")));
}

#[test]
fn only_samplers_main_reaches_conflict() {
    const HEAD: &str = "#version 450\nuniform sampler2D color;\nuniform samplerCube probe;\nout vec4 o;\n";
    // SuperTuxKart's degraded_ibl.frag: the function with the samplerCube is never called.
    assert!(!conflicts(&format!(
        "{HEAD}vec4 unused() {{ return texture(probe, vec3(1.0)); }}\nvoid main() {{ o = texture(color, vec2(0.0)); }}\n"
    )));
    // Nor by a function only it calls.
    assert!(!conflicts(&format!(
        "{HEAD}vec4 leaf() {{ return texture(probe, vec3(1.0)); }}\nvec4 unused() {{ return leaf(); }}\nvoid main() {{ o = texture(color, vec2(0.0)); }}\n"
    )));
    // Used in main, or in what main calls directly, through another function or as an argument: both active on unit 0.
    assert!(conflicts(&format!("{HEAD}void main() {{ o = texture(color, vec2(0.0)) + texture(probe, vec3(1.0)); }}\n")));
    assert!(conflicts(&format!(
        "{HEAD}vec4 leaf() {{ return texture(probe, vec3(1.0)); }}\nvec4 f() {{ return leaf(); }}\nvoid main() {{ o = texture(color, vec2(0.0)) + f(); }}\n"
    )));
    assert!(conflicts(&format!(
        "{HEAD}vec4 f(samplerCube s) {{ return texture(s, vec3(1.0)); }}\nvoid main() {{ o = texture(color, vec2(0.0)) + f(probe); }}\n"
    )));
    // An array and a struct member are found by their root names.
    assert!(conflicts(
        "#version 450\nuniform sampler2D color;\nuniform samplerCube probes[2];\nout vec4 o;\nvoid main() { o = texture(color, vec2(0.0)) + texture(probes[1], vec3(1.0)); }\n"
    ));
    assert!(conflicts(
        "#version 450\nstruct M { samplerCube probe; };\nuniform sampler2D color;\nuniform M m;\nout vec4 o;\nvoid main() { o = texture(color, vec2(0.0)) + texture(m.probe, vec3(1.0)); }\n"
    ));
}

#[test]
fn targets_and_program_uniforms() {
    let (mut c, p) = setup();
    let lf = loc(&c, p, "f");
    // glProgramUniform: any named program, current or not.
    let q = link(&mut c, VS, FS);
    c.use_program(0).unwrap();
    assert_eq!(c.uniform(lf, 1, U::F32(&[1.0]), 1, "glUniform1f").unwrap_err().code, GL_INVALID_OPERATION);
    c.program_uniform(q, loc(&c, q, "f"), 1, U::F32(&[2.5]), 1, "glProgramUniform1f").unwrap();
    assert_eq!(fv(&mut c, q, "f"), vec![2.5]);
    assert_eq!(fv(&mut c, p, "f"), vec![0.0]);
    // Bad program names.
    assert_eq!(c.program_uniform(4242, lf, 1, U::F32(&[1.0]), 1, "glProgramUniform1f").unwrap_err().code, GL_INVALID_VALUE);
    let s = c.create_shader(GL_VERTEX_SHADER).unwrap();
    assert_eq!(c.program_uniform(s, lf, 1, U::F32(&[1.0]), 1, "glProgramUniform1f").unwrap_err().code, GL_INVALID_OPERATION);
    // Location -1 still validates the program first, then is ignored.
    c.program_uniform(q, -1, 1, U::F32(&[1.0]), 1, "glProgramUniform1f").unwrap();
    // An unlinked program.
    let u = c.create_program();
    assert_eq!(c.program_uniform(u, 0, 1, U::F32(&[1.0]), 1, "glProgramUniform1f").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.program_uniform(u, -1, 1, U::F32(&[1.0]), 1, "glProgramUniform1f").unwrap(), ());
    // Matrices.
    let lm = loc(&c, q, "m3");
    c.program_uniform_matrix(q, lm, 1, false, 3, 3, U::F32(&[1.0; 9]), "glProgramUniformMatrix3fv").unwrap();
    assert_eq!(c.get_uniform_fv(q, lm).unwrap(), vec![1.0; 9]);
}

#[test]
fn query_errors_and_bufsize() {
    let (mut c, p) = setup();
    let lv = loc(&c, p, "v3");
    c.uniform(lv, 1, U::F32(&[1.0, 2.0, 3.0]), 3, "glUniform3f").unwrap();
    assert_eq!(c.get_uniform_fv(4242, lv).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_uniform_fv(p, 9999).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_uniform_fv(p, -1).unwrap_err().code, GL_INVALID_OPERATION);
    let u = c.create_program();
    assert_eq!(c.get_uniform_fv(u, 0).unwrap_err().code, GL_INVALID_OPERATION);
    // glGetnUniform: bufSize in bytes.
    assert_eq!(c.get_nuniform_fv(p, lv, 12).unwrap(), vec![1.0, 2.0, 3.0]);
    assert_eq!(c.get_nuniform_fv(p, lv, 11).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_nuniform_iv(p, lv, 12).unwrap(), vec![1, 2, 3]);
    assert_eq!(c.get_nuniform_uiv(p, lv, 8).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_nuniform_dv(p, lv, 23).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_nuniform_dv(p, lv, 24).unwrap(), vec![1.0, 2.0, 3.0]);
}

#[test]
fn float_to_integer_query_conversions() {
    let (mut c, p) = setup();
    let lv = loc(&c, p, "v3");
    c.uniform(lv, 1, U::F32(&[0.5, -0.5, -2.4]), 3, "glUniform3f").unwrap();
    // Rounded half away from zero; unsigned: negative values clamp to 0.
    assert_eq!(c.get_uniform_iv(p, lv).unwrap(), vec![1, -1, -2]);
    assert_eq!(c.get_uniform_uiv(p, lv).unwrap(), vec![1, 0, 0]);
    c.uniform(lv, 1, U::F32(&[2.5, 1e10, 3.4]), 3, "glUniform3f").unwrap();
    assert_eq!(c.get_uniform_iv(p, lv).unwrap(), vec![3, i32::MAX, 3]);
    assert_eq!(c.get_uniform_uiv(p, lv).unwrap(), vec![3, 1_410_065_408, 3]);
}

const FP64: &str = "#version 450
uniform double d;
uniform dvec3 dv3;
uniform dmat2 dm2;
uniform dmat3x2 dm32;
uniform double darr[2];
layout(location = 0) out vec4 c;
void main() { c = vec4(float(d + dv3.y + dm2[1][1] + dm32[2][1] + darr[0] + darr[1])); }
";

#[test]
fn doubles() {
    let (mut c, _) = test_context();
    let p = link(&mut c, VS, FP64);
    c.use_program(p).unwrap();
    let ld = loc(&c, p, "d");
    c.uniform(ld, 1, U::F64(&[1.0 / 3.0]), 1, "glUniform1d").unwrap();
    assert_eq!(c.get_uniform_dv(p, ld).unwrap(), vec![1.0 / 3.0]);
    assert_eq!(c.get_uniform_fv(p, ld).unwrap(), vec![(1.0f64 / 3.0) as f32]);
    assert_eq!(c.uniform(ld, 1, U::F32(&[1.0]), 1, "glUniform1f").unwrap_err().code, GL_INVALID_OPERATION);
    let l3 = loc(&c, p, "dv3");
    c.uniform(l3, 1, U::F64(&[1.5, 2.5, 3.5]), 3, "glUniform3dv").unwrap();
    assert_eq!(c.get_uniform_dv(p, l3).unwrap(), vec![1.5, 2.5, 3.5]);
    assert_eq!(c.get_uniform_iv(p, l3).unwrap(), vec![2, 3, 4]);
    let la = loc(&c, p, "darr");
    c.uniform(la, 2, U::F64(&[10.0, 20.0]), 1, "glUniform1dv").unwrap();
    assert_eq!(c.get_uniform_dv(p, loc(&c, p, "darr[1]")).unwrap(), vec![20.0]);
    // Double matrices: dmat2 and dmat3x2 (3 columns, 2 rows).
    let lm = loc(&c, p, "dm2");
    c.uniform_matrix(lm, 1, false, 2, 2, U::F64(&[1.0, 2.0, 3.0, 4.0]), "glUniformMatrix2dv").unwrap();
    assert_eq!(c.get_uniform_dv(p, lm).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    c.uniform_matrix(lm, 1, true, 2, 2, U::F64(&[1.0, 2.0, 3.0, 4.0]), "glUniformMatrix2dv").unwrap();
    assert_eq!(c.get_uniform_dv(p, lm).unwrap(), vec![1.0, 3.0, 2.0, 4.0]);
    let l32 = loc(&c, p, "dm32");
    let m: Vec<f64> = (1..=6).map(f64::from).collect();
    c.uniform_matrix(l32, 1, false, 3, 2, U::F64(&m), "glUniformMatrix3x2dv").unwrap();
    assert_eq!(c.get_uniform_dv(p, l32).unwrap(), m);
    assert_eq!(c.uniform_matrix(l32, 1, false, 3, 2, U::F32(&[0.0; 6]), "glUniformMatrix3x2fv").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform_matrix(lm, 1, false, 2, 2, U::F64(&[0.0; 4]), "glUniformMatrix2dv").map(|_| ()), Ok(()));
}

const INT64: &str = "#version 450
#extension GL_ARB_gpu_shader_int64 : require
uniform int64_t a;
uniform uint64_t b;
uniform i64vec2 av2;
uniform u64vec3 bv3;
uniform int64_t arr[2];
layout(location = 0) out vec4 c;
void main() { c = vec4(float(a) + float(b) + float(av2.y) + float(bv3.z) + float(arr[0] + arr[1])); }
";

#[test]
fn int64_uniforms() {
    let (mut c, _) = test_context();
    let p = link(&mut c, VS, INT64);
    c.use_program(p).unwrap();
    let la = loc(&c, p, "a");
    let lb = loc(&c, p, "b");
    c.uniform(la, 1, U::I64(&[i64::MIN + 5]), 1, "glUniform1i64ARB").unwrap();
    assert_eq!(c.get_uniform_i64v(p, la).unwrap(), vec![i64::MIN + 5]);
    // The same bits read unsigned.
    assert_eq!(c.get_uniform_ui64v(p, la).unwrap(), vec![(i64::MIN + 5) as u64]);
    c.uniform(lb, 1, U::U64(&[u64::MAX - 1]), 1, "glUniform1ui64ARB").unwrap();
    assert_eq!(c.get_uniform_ui64v(p, lb).unwrap(), vec![u64::MAX - 1]);
    assert_eq!(c.get_uniform_i64v(p, lb).unwrap(), vec![-2]);
    // Mixing signed and unsigned entry points is an error; so is a 32-bit one.
    assert_eq!(c.uniform(la, 1, U::U64(&[1]), 1, "glUniform1ui64ARB").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform(lb, 1, U::I64(&[1]), 1, "glUniform1i64ARB").unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.uniform(la, 1, U::I32(&[1]), 1, "glUniform1i").unwrap_err().code, GL_INVALID_OPERATION);
    // Vectors and arrays.
    let l2 = loc(&c, p, "av2");
    c.uniform(l2, 1, U::I64(&[-1, 1 << 40]), 2, "glUniform2i64vARB").unwrap();
    assert_eq!(c.get_uniform_i64v(p, l2).unwrap(), vec![-1, 1 << 40]);
    let l3 = loc(&c, p, "bv3");
    c.uniform(l3, 1, U::U64(&[1, 2, u64::MAX]), 3, "glUniform3ui64vARB").unwrap();
    assert_eq!(c.get_uniform_ui64v(p, l3).unwrap(), vec![1, 2, u64::MAX]);
    let lar = loc(&c, p, "arr");
    c.uniform(lar, 2, U::I64(&[11, -22]), 1, "glUniform1i64vARB").unwrap();
    assert_eq!(c.get_uniform_i64v(p, loc(&c, p, "arr[1]")).unwrap(), vec![-22]);
    // 32-bit queries of 64-bit uniforms (through numbers).
    assert_eq!(c.get_uniform_iv(p, loc(&c, p, "arr[0]")).unwrap(), vec![11]);
    // glGetn: bufSize in bytes.
    assert_eq!(c.get_nuniform_i64v(p, l2, 16).unwrap(), vec![-1, 1 << 40]);
    assert_eq!(c.get_nuniform_i64v(p, l2, 15).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_nuniform_ui64v(p, l3, 24).unwrap().len(), 3);
    // 64-bit queries of ordinary uniforms convert like glGetUniformiv.
    let q = link(&mut c, VS, FS);
    c.use_program(q).unwrap();
    let lv = loc(&c, q, "v3");
    c.uniform(lv, 1, U::F32(&[2.5, -0.5, 1.0]), 3, "glUniform3f").unwrap();
    assert_eq!(c.get_uniform_i64v(q, lv).unwrap(), vec![3, -1, 1]);
    assert_eq!(c.get_uniform_ui64v(q, lv).unwrap(), vec![3, 0, 1]);
}

const SUB_VS: &str = "#version 450
layout(location = 0) in vec4 pos;
subroutine vec4 Tint(vec4 c);
subroutine(Tint) vec4 red(vec4 c) { return c * vec4(1.0, 0.0, 0.0, 1.0); }
subroutine(Tint) vec4 green(vec4 c) { return c * vec4(0.0, 1.0, 0.0, 1.0); }
subroutine(Tint) vec4 blue(vec4 c) { return c * vec4(0.0, 0.0, 1.0, 1.0); }
subroutine vec4 Other(vec4 c);
subroutine(Other) vec4 same(vec4 c) { return c; }
subroutine uniform Tint tint;
subroutine uniform Tint tints[2];
subroutine uniform Other other;
void main() { gl_Position = other(tint(pos) + tints[0](pos) + tints[1](pos)); }
";

const FS_PLAIN: &str = "#version 450\nlayout(location = 0) out vec4 c;\nvoid main() { c = vec4(1.0); }\n";

#[test]
fn subroutine_queries_and_selection() {
    let (mut c, _) = test_context();
    let p = link(&mut c, SUB_VS, FS_PLAIN);
    let vs = GL_VERTEX_SHADER;
    assert_eq!(c.get_program_stage_iv(p, vs, GL_ACTIVE_SUBROUTINES).unwrap(), 4);
    assert_eq!(c.get_program_stage_iv(p, vs, GL_ACTIVE_SUBROUTINE_UNIFORMS).unwrap(), 3);
    assert_eq!(c.get_program_stage_iv(p, vs, GL_ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS).unwrap(), 4);
    assert_eq!(c.get_program_stage_iv(p, vs, GL_ACTIVE_SUBROUTINE_MAX_LENGTH).unwrap(), 6);
    assert_eq!(c.get_program_stage_iv(p, vs, GL_ACTIVE_SUBROUTINE_UNIFORM_MAX_LENGTH).unwrap(), 9);
    assert_eq!(c.get_program_stage_iv(p, GL_FRAGMENT_SHADER, GL_ACTIVE_SUBROUTINES).unwrap(), 0);
    assert_eq!(c.get_program_stage_iv(p, vs, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_program_stage_iv(p, GL_TRIANGLES, GL_ACTIVE_SUBROUTINES).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_program_stage_iv(4242, vs, GL_ACTIVE_SUBROUTINES).unwrap_err().code, GL_INVALID_VALUE);

    // Names and indices.
    let idx = |c: &mut Context, n: &str| c.get_subroutine_index(p, vs, n).unwrap();
    let mut idxs: Vec<u32> = ["red", "green", "blue", "same"].iter().map(|n| idx(&mut c, n)).collect();
    idxs.sort_unstable();
    assert_eq!(idxs, vec![0, 1, 2, 3]);
    assert_eq!(idx(&mut c, "nope"), GL_INVALID_INDEX);
    let red = idx(&mut c, "red");
    assert_eq!(c.get_active_subroutine_name(p, vs, red).unwrap(), "red");
    assert_eq!(c.get_active_subroutine_name(p, vs, 99).unwrap_err().code, GL_INVALID_VALUE);

    // Uniform locations: scalars, arrays (element names).
    let lt = c.get_subroutine_uniform_location(p, vs, "tint").unwrap();
    let la = c.get_subroutine_uniform_location(p, vs, "tints").unwrap();
    let la1 = c.get_subroutine_uniform_location(p, vs, "tints[1]").unwrap();
    let lo = c.get_subroutine_uniform_location(p, vs, "other").unwrap();
    assert!(lt >= 0 && la >= 0 && lo >= 0);
    assert_eq!(la1, la + 1);
    let mut all = vec![lt, la, la + 1, lo];
    all.sort_unstable();
    assert_eq!(all, vec![0, 1, 2, 3]);
    assert_eq!(c.get_subroutine_uniform_location(p, vs, "tints[2]").unwrap(), -1);
    assert_eq!(c.get_subroutine_uniform_location(p, vs, "tint[0]").unwrap(), -1);
    assert_eq!(c.get_subroutine_uniform_location(p, vs, "nope").unwrap(), -1);
    assert_eq!(c.get_subroutine_uniform_location(p, GL_FRAGMENT_SHADER, "tint").unwrap(), -1);

    // Uniform properties.
    let n_uniforms = c.get_program_stage_iv(p, vs, GL_ACTIVE_SUBROUTINE_UNIFORMS).unwrap() as u32;
    let iu = (0..n_uniforms).find(|i| c.get_active_subroutine_uniform_name(p, vs, *i).unwrap() == "tints[0]").unwrap();
    assert_eq!(c.get_active_subroutine_uniform_iv(p, vs, iu, GL_UNIFORM_SIZE).unwrap(), vec![2]);
    assert_eq!(c.get_active_subroutine_uniform_iv(p, vs, iu, GL_UNIFORM_NAME_LENGTH).unwrap(), vec![9]);
    assert_eq!(c.get_active_subroutine_uniform_iv(p, vs, iu, GL_NUM_COMPATIBLE_SUBROUTINES).unwrap(), vec![3]);
    let mut comp = c.get_active_subroutine_uniform_iv(p, vs, iu, GL_COMPATIBLE_SUBROUTINES).unwrap();
    comp.sort_unstable();
    let mut want: Vec<i32> = ["red", "green", "blue"].iter().map(|n| idx(&mut c, n) as i32).collect();
    want.sort_unstable();
    assert_eq!(comp, want);
    assert_eq!(c.get_active_subroutine_uniform_iv(p, vs, 99, GL_UNIFORM_SIZE).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_active_subroutine_uniform_iv(p, vs, iu, 0x1234).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.get_active_subroutine_uniform_name(p, vs, 99).unwrap_err().code, GL_INVALID_VALUE);

    // An unlinked program.
    let u = c.create_program();
    assert_eq!(c.get_subroutine_index(u, vs, "red").unwrap_err().code, GL_INVALID_OPERATION);

    // Selection needs a current program providing the stage.
    let sel0 = [0u32, 0, 0, 0];
    assert_eq!(c.uniform_subroutines_uiv(vs, 4, &sel0).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_uniform_subroutine_uiv(vs, 0).unwrap_err().code, GL_INVALID_OPERATION);
    c.use_program(p).unwrap();
    assert_eq!(c.uniform_subroutines_uiv(0x1234, 4, &sel0).unwrap_err().code, GL_INVALID_ENUM);
    assert_eq!(c.uniform_subroutines_uiv(GL_COMPUTE_SHADER, 4, &sel0).unwrap_err().code, GL_INVALID_OPERATION);
    // The fragment stage is active but has no subroutine uniform locations.
    assert_eq!(c.uniform_subroutines_uiv(GL_FRAGMENT_SHADER, 4, &sel0).unwrap_err().code, GL_INVALID_VALUE);
    c.uniform_subroutines_uiv(GL_FRAGMENT_SHADER, 0, &[]).unwrap();
    // Defaults: the lowest compatible subroutine of each uniform.
    let defaults: Vec<u32> = (0..4).map(|l| c.get_uniform_subroutine_uiv(vs, l).unwrap()).collect();
    assert_eq!(defaults[lo as usize], idx(&mut c, "same"));
    for l in [lt, la, la + 1] {
        assert_eq!(defaults[l as usize], idxs[0].min(idx(&mut c, "red").min(idx(&mut c, "green")).min(idx(&mut c, "blue"))));
    }
    // Count must be GL_ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS.
    assert_eq!(c.uniform_subroutines_uiv(vs, 3, &sel0).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.uniform_subroutines_uiv(vs, 4, &sel0[..3]).unwrap_err().code, GL_INVALID_VALUE);
    // An index past the active subroutines, an incompatible one: nothing changes.
    let (green, blue, same) = (idx(&mut c, "green"), idx(&mut c, "blue"), idx(&mut c, "same"));
    let mut sel = defaults.clone();
    sel[lt as usize] = 99;
    assert_eq!(c.uniform_subroutines_uiv(vs, 4, &sel).unwrap_err().code, GL_INVALID_VALUE);
    sel[lt as usize] = same;
    assert_eq!(c.uniform_subroutines_uiv(vs, 4, &sel).unwrap_err().code, GL_INVALID_OPERATION);
    assert_eq!(c.get_uniform_subroutine_uiv(vs, lt).unwrap(), defaults[lt as usize]);
    // A valid selection.
    sel[lt as usize] = green;
    sel[la as usize] = blue;
    sel[(la + 1) as usize] = green;
    sel[lo as usize] = same;
    c.uniform_subroutines_uiv(vs, 4, &sel).unwrap();
    assert_eq!((0..4).map(|l| c.get_uniform_subroutine_uiv(vs, l).unwrap()).collect::<Vec<_>>(), sel);
    assert_eq!(c.get_uniform_subroutine_uiv(vs, 4).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.get_uniform_subroutine_uiv(vs, -1).unwrap_err().code, GL_INVALID_VALUE);

    // The selection words the draw path reads, and their copy into the uniform block.
    let s = c.stage_selection(gl_shader::translator::ShaderStage::Vertex).unwrap();
    assert_eq!(s.sel, sel);
    assert_eq!(s.program, p);
    assert!(c.stage_selection(gl_shader::translator::ShaderStage::Fragment).is_none());
    let v0 = version(&c, p);
    c.update_subroutine_states(p);
    assert!(version(&c, p) > v0);
    let v1 = version(&c, p);
    c.update_subroutine_states(p);
    assert_eq!(version(&c, p), v1);
    {
        let share = c.share.clone();
        let t = share.lock();
        let pr = t.program(p, "t").unwrap();
        let l = pr.layout.as_ref().unwrap();
        let base = l.subroutine_base[&gl_shader::translator::ShaderStage::Vertex];
        for (i, want) in sel.iter().enumerate() {
            let off = (l.subroutine_state_offset + (base + i as i64) * 16) as usize;
            assert_eq!(u32::from_le_bytes(pr.uniform_data[off..off + 4].try_into().unwrap()), *want);
        }
    }

    // glUseProgram resets the selection; a relink does too.
    c.use_program(0).unwrap();
    c.use_program(p).unwrap();
    assert_eq!(c.get_uniform_subroutine_uiv(vs, lt).unwrap(), defaults[lt as usize]);
}

#[test]
fn subroutine_name_helpers() {
    assert_eq!(subroutine_stage(GL_VERTEX_SHADER), Some(gl_shader::translator::ShaderStage::Vertex));
    assert_eq!(subroutine_stage(GL_TESS_CONTROL_SHADER), Some(gl_shader::translator::ShaderStage::TessControl));
    assert_eq!(subroutine_stage(GL_TRIANGLES), None);
    assert_eq!(subroutine_interface(GL_COMPUTE_SUBROUTINE_UNIFORM), Some((gl_shader::translator::ShaderStage::Compute, true)));
    assert_eq!(subroutine_interface(GL_GEOMETRY_SUBROUTINE), Some((gl_shader::translator::ShaderStage::Geometry, false)));
    assert_eq!(subroutine_interface(GL_VERTEX_SHADER), None);
    assert_eq!(active_subroutine_count(None), 0);
    assert_eq!(subroutine_uniform_location(None, "x"), -1);
}

#[test]
fn subroutine_index_and_location_gaps() {
    let (mut c, _) = test_context();
    let vs = "#version 450
layout(location = 0) in vec4 pos;
subroutine vec4 Tint(vec4 c);
layout(index = 2) subroutine(Tint) vec4 red(vec4 c) { return c * vec4(1.0, 0.0, 0.0, 1.0); }
layout(location = 1) subroutine uniform Tint tint;
void main() { gl_Position = tint(pos); }
";
    let p = link(&mut c, vs, FS_PLAIN);
    let st = GL_VERTEX_SHADER;
    assert_eq!(c.get_program_stage_iv(p, st, GL_ACTIVE_SUBROUTINES).unwrap(), 3);
    assert_eq!(c.get_program_stage_iv(p, st, GL_ACTIVE_SUBROUTINE_UNIFORM_LOCATIONS).unwrap(), 2);
    c.use_program(p).unwrap();
    // GL 4.6 section 7.14: an unused location reads INVALID_INDEX without an error.
    assert_eq!(c.get_uniform_subroutine_uiv(st, 0).unwrap(), GL_INVALID_INDEX);
    assert_eq!(c.get_uniform_subroutine_uiv(st, 1).unwrap(), 2);
    // GL 4.6 section 7.9: an index below ACTIVE_SUBROUTINES that no active subroutine has is INVALID_VALUE.
    assert_eq!(c.uniform_subroutines_uiv(st, 2, &[0, 0]).unwrap_err().code, GL_INVALID_VALUE);
    assert_eq!(c.uniform_subroutines_uiv(st, 2, &[0, 1]).unwrap_err().code, GL_INVALID_VALUE);
    // The unused location's value is ignored.
    c.uniform_subroutines_uiv(st, 2, &[7, 2]).unwrap();
    assert_eq!(c.get_uniform_subroutine_uiv(st, 1).unwrap(), 2);
}
