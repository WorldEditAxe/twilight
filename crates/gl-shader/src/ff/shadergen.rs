//! Port of `src/gl/ff/shadergen.ts`: fixed-function vertex and fragment processing as generated shaders (like
//! Mesa's ffvertex_prog / ff_fragment_shader). The context derives a compact key from the fixed-function state
//! and compiles the GLSL below (compatibility profile GLSL: the state reaches it through the built-in uniforms
//! gl_ModelViewMatrix, gl_LightSource[], gl_TextureEnvColor[], gl_Fog, ...), cached per key.

use super::gl::*;
use super::keys::*;
use crate::jsnum;
use indexmap::IndexMap;

/// `f`: a float literal (integers get a `.0`).
fn f(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 {
        format!("{}.0", jsnum::fmt(x))
    } else {
        jsnum::fmt(x)
    }
}

// ---------------------------------------------------------------------------
// Vertex

#[derive(Clone, Copy, PartialEq)]
enum Prop {
    Ambient,
    Diffuse,
    Specular,
    Emission,
}

impl Prop {
    fn name(self) -> &'static str {
        match self {
            Prop::Ambient => "ambient",
            Prop::Diffuse => "diffuse",
            Prop::Specular => "specular",
            Prop::Emission => "emission",
        }
    }
}

/// The matrices of the blend `b` as (mat4 name, mat3 name) pairs: `_ff_bm{i}` / `_ff_bn{i}` for the units 1.., and
/// `_ff_pm{k}` / `_ff_pn{k}` for the palette matrices (unit 0 is the builtin `gl_ModelViewMatrix`).
fn blend_pairs(b: FFBlend) -> Vec<(String, String)> {
    let unit = |i: usize| (format!("_ff_bm{i}"), format!("_ff_bn{i}"));
    match b {
        FFBlend::Off => vec![],
        FFBlend::Weighting => vec![unit(1)],
        FFBlend::Units(n) => (1..n as usize).map(unit).collect(),
        FFBlend::Palette { palette, .. } => (0..palette as usize).map(|k| (format!("_ff_pm{k}"), format!("_ff_pn{k}"))).collect(),
    }
}

/// The uniform columns of the blend matrices: vec4 columns of each mat4 and vec3 columns of each mat3.
fn blend_decls(b: FFBlend) -> String {
    let mut out = String::new();
    for (m, nm) in blend_pairs(b) {
        for c in 0..4 {
            out.push_str(&format!("uniform vec4 {m}c{c};\n"));
        }
        for c in 0..3 {
            out.push_str(&format!("uniform vec3 {nm}c{c};\n"));
        }
    }
    out
}

/// The position and normal of a vertex blend (`n` is defined when `need_normal`), ending with the clip position.
fn blend_vertex_lines(b: FFBlend, need_normal: bool) -> Vec<String> {
    const C: [char; 4] = ['x', 'y', 'z', 'w'];
    let mut l: Vec<String> = Vec::new();
    for (m, nm) in blend_pairs(b) {
        l.push(format!("  mat4 {m} = mat4({m}c0, {m}c1, {m}c2, {m}c3);"));
        if need_normal {
            l.push(format!("  mat3 {nm} = mat3({nm}c0, {nm}c1, {nm}c2);"));
        }
    }
    match b {
        FFBlend::Off => {}
        FFBlend::Weighting => {
            l.push("  float vw = gl_WeightARB.x;".into());
            l.push("  vec4 eye = vw * (gl_ModelViewMatrix * gl_Vertex) + (1.0 - vw) * (_ff_bm1 * gl_Vertex);".into());
            if need_normal {
                l.push("  vec3 n = vw * (gl_NormalMatrix * gl_Normal) + (1.0 - vw) * (_ff_bn1 * gl_Normal);".into());
            }
        }
        FFBlend::Units(n) => {
            l.push("  vec4 eye = vec4(0.0);".into());
            if need_normal {
                l.push("  vec3 n = vec3(0.0);".into());
            }
            for i in 0..n as usize {
                let (m, nm) = if i == 0 {
                    ("gl_ModelViewMatrix".to_string(), "gl_NormalMatrix".to_string())
                } else {
                    (format!("_ff_bm{i}"), format!("_ff_bn{i}"))
                };
                l.push(format!("  eye += gl_WeightARB.{} * ({m} * gl_Vertex);", C[i]));
                if need_normal {
                    l.push(format!("  n += gl_WeightARB.{} * ({nm} * gl_Normal);", C[i]));
                }
            }
        }
        FFBlend::Palette { units, palette } => {
            l.push("  vec4 eye = vec4(0.0);".into());
            if need_normal {
                l.push("  vec3 n = vec3(0.0);".into());
            }
            for i in 0..units as usize {
                let c = C[i];
                l.push(format!("  float _ffi{i} = floor(gl_MatrixIndexARB.{c} + 0.5);"));
                let pick = |prefix: &str| {
                    let last = format!("{prefix}{}", palette - 1);
                    (0..palette - 1).rev().fold(last, |rest, k| format!("(_ffi{i} == {k}.0 ? {prefix}{k} : {rest})"))
                };
                l.push(format!("  mat4 _ffpm{i} = {};", pick("_ff_pm")));
                l.push(format!("  eye += gl_WeightARB.{c} * (_ffpm{i} * gl_Vertex);"));
                if need_normal {
                    l.push(format!("  mat3 _ffpn{i} = {};", pick("_ff_pn")));
                    l.push(format!("  n += gl_WeightARB.{c} * (_ffpn{i} * gl_Normal);"));
                }
            }
        }
    }
    l.push("  gl_Position = gl_ProjectionMatrix * eye;".into());
    l.push("  gl_ClipVertex = eye;".into());
    l
}

pub fn ff_vertex_shader(k: &FFVertexKey) -> String {
    let mut l: Vec<String> = Vec::new();
    let need_normal = k.lighting
        || k.tex_coords.iter().any(|t| {
            t.is_some_and(|t| t.iter().any(|&m| m == GL_SPHERE_MAP || m == GL_REFLECTION_MAP || m == GL_NORMAL_MAP))
        });
    if k.blend == FFBlend::Off {
        l.push("  vec4 eye = gl_ModelViewMatrix * gl_Vertex;".into());
        // Same expression as ftransform(): position invariance between fixed function and shaders.
        l.push("  gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;".into());
        l.push("  gl_ClipVertex = eye;".into());
    } else {
        l.extend(blend_vertex_lines(k.blend, need_normal));
    }
    if need_normal {
        if k.blend == FFBlend::Off {
            l.push("  vec3 n = gl_NormalMatrix * gl_Normal;".into());
        }
        if k.rescale_normal && !k.normalize {
            l.push("  n = n * gl_NormalScale;".into());
        }
        if k.normalize {
            l.push("  n = normalize(n);".into());
        }
    }
    if k.lighting {
        let cm = k.color_material;
        let tracks = |face: usize, prop: Prop| -> bool {
            let Some(cm) = cm else { return false };
            let face_ok = cm.face == GL_FRONT_AND_BACK || (if cm.face == GL_FRONT { face == 0 } else { face == 1 });
            if !face_ok {
                return false;
            }
            match cm.mode {
                GL_AMBIENT_AND_DIFFUSE => prop == Prop::Ambient || prop == Prop::Diffuse,
                GL_AMBIENT => prop == Prop::Ambient,
                GL_DIFFUSE => prop == Prop::Diffuse,
                GL_SPECULAR => prop == Prop::Specular,
                GL_EMISSION => prop == Prop::Emission,
                _ => false,
            }
        };
        let faces: &[usize] = if k.two_side { &[0, 1] } else { &[0] };
        let vm = k.vertex_materials.is_some();
        for &face in faces {
            let ff = if face == 1 { "b" } else { "f" };
            let mat = if face == 1 { "gl_BackMaterial" } else { "gl_FrontMaterial" };
            for (pi, p) in [Prop::Ambient, Prop::Diffuse, Prop::Specular, Prop::Emission].into_iter().enumerate() {
                let src = if tracks(face, p) {
                    "gl_Color".to_string()
                } else if vm {
                    format!("_ffm[gl_VertexID * 10 + {}]", face * 5 + pi)
                } else {
                    format!("{}.{}", mat, p.name())
                };
                l.push(format!("  vec4 {}_{} = {};", ff, p.name(), src));
            }
            let shin = if vm { format!("_ffm[gl_VertexID * 10 + {}].x", face * 5 + 4) } else { format!("{}.shininess", mat) };
            l.push(format!("  float {}_shin = {};", ff, shin));
            l.push(format!("  vec3 {ff}_amb = {ff}_emission.rgb + {ff}_ambient.rgb * gl_LightModel.ambient.rgb;"));
            l.push(format!("  vec3 {ff}_dif = vec3(0.0);"));
            l.push(format!("  vec3 {ff}_spec = vec3(0.0);"));
        }
        l.push("  vec3 V = eye.xyz / eye.w;".into());
        if k.local_viewer {
            l.push("  vec3 VE = normalize(-V);".into());
        }
        for lt in &k.lights {
            let ls = format!("gl_LightSource[{}]", lt.index);
            l.push("  {".into());
            if lt.positional {
                l.push(format!("    vec3 VP = {ls}.position.xyz / {ls}.position.w - V;"));
                l.push("    float d = length(VP);".into());
                l.push("    VP = VP / d;".into());
                l.push(format!(
                    "    float att = 1.0 / ({ls}.constantAttenuation + {ls}.linearAttenuation * d + {ls}.quadraticAttenuation * d * d);"
                ));
            } else {
                l.push(format!("    vec3 VP = normalize({ls}.position.xyz);"));
                l.push("    float att = 1.0;".into());
            }
            if lt.spot {
                l.push(format!("    float sd = dot(-VP, normalize({ls}.spotDirection));"));
                l.push(format!(
                    "    att *= sd >= {ls}.spotCosCutoff ? ({ls}.spotExponent == 0.0 ? 1.0 : pow(max(sd, 0.0), {ls}.spotExponent)) : 0.0;"
                ));
            }
            l.push(format!(
                "    vec3 H = normalize(VP + {});",
                if k.local_viewer { "VE" } else { "vec3(0.0, 0.0, 1.0)" }
            ));
            for &face in faces {
                let ff = if face == 1 { "b" } else { "f" };
                let nn = if face == 1 { "-n" } else { "n" };
                l.push("    {".into());
                l.push(format!("      float nDotVP = max(dot({nn}, VP), 0.0);"));
                l.push(format!("      float nDotH = max(dot({nn}, H), 0.0);"));
                l.push(format!("      float sp = nDotVP > 0.0 ? ({ff}_shin == 0.0 ? 1.0 : pow(nDotH, {ff}_shin)) : 0.0;"));
                l.push(format!("      {ff}_amb += att * {ls}.ambient.rgb * {ff}_ambient.rgb;"));
                l.push(format!("      {ff}_dif += att * nDotVP * {ls}.diffuse.rgb * {ff}_diffuse.rgb;"));
                l.push(format!("      {ff}_spec += att * sp * {ls}.specular.rgb * {ff}_specular.rgb;"));
                l.push("    }".into());
            }
            l.push("  }".into());
        }
        for &face in faces {
            let ff = if face == 1 { "b" } else { "f" };
            let out = if face == 1 { "Back" } else { "Front" };
            // GL 4.6 compatibility 12.2.1.1: the alpha of the lit secondary color is always 1.
            if k.separate_specular {
                l.push(format!("  gl_{out}Color = vec4({ff}_amb + {ff}_dif, {ff}_diffuse.a);"));
                l.push(format!("  gl_{out}SecondaryColor = vec4({ff}_spec, 1.0);"));
            } else {
                l.push(format!("  gl_{out}Color = vec4({ff}_amb + {ff}_dif + {ff}_spec, {ff}_diffuse.a);"));
                l.push(format!("  gl_{out}SecondaryColor = vec4(0.0, 0.0, 0.0, 1.0);"));
            }
        }
        if !k.two_side {
            l.push("  gl_BackColor = gl_FrontColor;".into());
            l.push("  gl_BackSecondaryColor = gl_FrontSecondaryColor;".into());
        }
    } else {
        l.push("  gl_FrontColor = gl_Color;".into());
        l.push("  gl_BackColor = gl_Color;".into());
        l.push("  gl_FrontSecondaryColor = gl_SecondaryColor;".into());
        l.push("  gl_BackSecondaryColor = gl_SecondaryColor;".into());
    }
    for (i, gen) in k.tex_coords.iter().enumerate() {
        let Some(gen) = gen else { continue };
        let needs_u = gen.iter().any(|&m| m == GL_SPHERE_MAP || m == GL_REFLECTION_MAP);
        l.push("  {".into());
        l.push(format!("    vec4 tc = gl_MultiTexCoord{i};"));
        if k.deform_tex {
            l.push("    vec3 _tp;".into());
            l.push("    mat3 _tj;".into());
            l.push("    _tffd_eval(tc.xyz, _tp, _tj);".into());
            l.push("    tc.xyz = _tp;".into());
        }
        if needs_u {
            l.push("    vec3 u = normalize(eye.xyz);".into());
            l.push("    vec3 r = u - 2.0 * n * dot(n, u);".into());
            if gen.iter().any(|&m| m == GL_SPHERE_MAP) {
                l.push("    float sm = 2.0 * sqrt(r.x * r.x + r.y * r.y + (r.z + 1.0) * (r.z + 1.0));".into());
            }
        }
        for (c, &m) in gen.iter().enumerate() {
            if m == 0 {
                continue;
            }
            let cc = ["S", "T", "R", "Q"][c];
            let comp = ["x", "y", "z", "w"][c];
            let e = match m {
                GL_OBJECT_LINEAR => format!("dot(gl_ObjectPlane{cc}[{i}], gl_Vertex)"),
                GL_EYE_LINEAR => format!("dot(gl_EyePlane{cc}[{i}], eye)"),
                GL_SPHERE_MAP => {
                    if c < 2 { format!("r.{comp} / sm + 0.5") } else { format!("tc.{comp}") }
                }
                GL_REFLECTION_MAP => {
                    if c < 3 { format!("r.{comp}") } else { format!("tc.{comp}") }
                }
                GL_NORMAL_MAP => {
                    if c < 3 { format!("n.{comp}") } else { format!("tc.{comp}") }
                }
                _ => format!("tc.{comp}"),
            };
            l.push(format!("    tc.{comp} = {e};"));
        }
        l.push(format!("    gl_TexCoord[{i}] = gl_TextureMatrix[{i}] * tc;"));
        l.push("  }".into());
    }
    // GL_FRAGMENT_DEPTH: the signed eye distance -z_e, made absolute per fragment (abs() per vertex over-fogs
    // primitives that cross the eye plane).
    // NV_fog_distance: the radial eye distance, or the signed eye plane distance (z_e, as Mesa).
    l.push(
        if k.fog_coord {
            "  gl_FogFragCoord = gl_FogCoord;"
        } else if k.fog_distance == Some(GL_EYE_RADIAL_NV) {
            "  gl_FogFragCoord = length(eye.xyz);"
        } else if k.fog_distance == Some(GL_EYE_PLANE) {
            "  gl_FogFragCoord = eye.z;"
        } else {
            "  gl_FogFragCoord = -eye.z;"
        }
        .into(),
    );
    if k.point_attenuation {
        l.push("  {".into());
        // The eye distance as Mesa computes it (|z_e|; piglit arb_point_parameters-point-attenuation expects it)
        // rather than the full eye-space length.
        l.push("    float d = abs(eye.z);".into());
        l.push("    float s = gl_Point.size * sqrt(1.0 / (gl_Point.distanceConstantAttenuation + gl_Point.distanceLinearAttenuation * d + gl_Point.distanceQuadraticAttenuation * d * d));".into());
        l.push("    gl_PointSize = clamp(s, gl_Point.sizeMin, gl_Point.sizeMax);".into());
        l.push("  }".into());
    }
    let decl = match k.vertex_materials {
        Some(b) if k.lighting => format!("layout(std430, binding = {b}) readonly buffer _FFMat {{ vec4 _ffm[]; }};\n"),
        _ => String::new(),
    };
    let mut body = l.join("\n");
    let mut decl = format!("{decl}{}", blend_decls(k.blend));
    if k.deform_tex {
        decl.push_str(&ffd_texture_helper());
    }
    if k.deform_geom {
        // The deformed position and normal replace gl_Vertex and gl_Normal in the whole body.
        body = replace_ident(&body, "gl_Vertex", "_ff_pos");
        body = replace_ident(&body, "gl_Normal", "_ff_nrm");
        body = format!("{}\n{body}", deform_preamble());
        decl.push_str(FFD_HELPER);
    }
    format!("#version 460 compatibility\n// fixed-function vertex processing\n{decl}void main() {{\n{body}\n}}\n")
}

/// Whole-identifier replacement of `from` by `to` in shader text.
fn replace_ident(s: &str, from: &str, to: &str) -> String {
    let is_id = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find(from) {
        let before_ok = rest[..at].chars().next_back().map_or(true, |c| !is_id(c));
        let after_ok = rest[at + from.len()..].chars().next().map_or(true, |c| !is_id(c));
        out.push_str(&rest[..at]);
        out.push_str(if before_ok && after_ok { to } else { from });
        rest = &rest[at + from.len()..];
    }
    out.push_str(rest);
    out
}

/// The start of `main` of a deformed vertex: the deformed position `_ff_pos` and normal `_ff_nrm`.
fn deform_preamble() -> &'static str {
    "  vec4 _ff_pos = gl_Vertex;
  vec3 _ff_nrm = gl_Normal;
  {
    vec3 _ff_dp;
    mat3 _ff_dj;
    _ffd_eval(gl_Vertex.xyz, _ff_dp, _ff_dj);
    _ff_pos = vec4(_ff_dp, gl_Vertex.w);
    mat3 _ff_dm = transpose(_ff_dj);
    if (abs(determinant(_ff_dm)) > 1e-12) { _ff_nrm = inverse(_ff_dm) * gl_Normal; }
  }"
}

/// The texture deformation's copy of [`FFD_HELPER`] (uniforms `_ff_tffd_*`, functions `_tffd_*`).
fn ffd_texture_helper() -> String {
    FFD_HELPER.replace("_ff_ffd_", "_ff_tffd_").replace("_ffd_", "_tffd_")
}

/// GL_SGIX_polynomial_ffd: the Bernstein evaluation of the geometry map (`_ff_ffd_ord`: orders, `_ff_ffd_dom`: the
/// (lower, upper) bounds of u, v, w, `_ff_ffd_pts`: the control points at `(i * order_v + j) * order_w + k`).
const FFD_HELPER: &str = "uniform ivec3 _ff_ffd_ord;
uniform vec2 _ff_ffd_dom[3];
uniform vec4 _ff_ffd_pts[64];
float _ffd_binom(int n, int k) {
  float r = 1.0;
  for (int q = 1; q < 64; q++) { if (q > k) { break; } r = r * float(n - k + q) / float(q); }
  return r;
}
float _ffd_pow(float x, int n) {
  float r = 1.0;
  for (int q = 0; q < 64; q++) { if (q >= n) { break; } r *= x; }
  return r;
}
float _ffd_bern(int n, int i, float t) {
  if (i < 0 || i >= n) { return 0.0; }
  return _ffd_binom(n - 1, i) * _ffd_pow(t, i) * _ffd_pow(1.0 - t, n - 1 - i);
}
float _ffd_dbern(int n, int i, float t) {
  if (n < 2) { return 0.0; }
  return float(n - 1) * (_ffd_bern(n - 1, i - 1, t) - _ffd_bern(n - 1, i, t));
}
void _ffd_eval(vec3 x, out vec3 p, out mat3 jac) {
  float wu = _ff_ffd_dom[0].y - _ff_ffd_dom[0].x;
  float wv = _ff_ffd_dom[1].y - _ff_ffd_dom[1].x;
  float ww = _ff_ffd_dom[2].y - _ff_ffd_dom[2].x;
  float tu = (x.x - _ff_ffd_dom[0].x) / wu;
  float tv = (x.y - _ff_ffd_dom[1].x) / wv;
  float tw = (x.z - _ff_ffd_dom[2].x) / ww;
  p = vec3(0.0);
  vec3 du = vec3(0.0);
  vec3 dv = vec3(0.0);
  vec3 dw = vec3(0.0);
  for (int i = 0; i < 64; i++) {
    if (i >= _ff_ffd_ord.x) { break; }
    for (int j = 0; j < 64; j++) {
      if (j >= _ff_ffd_ord.y) { break; }
      for (int k = 0; k < 64; k++) {
        if (k >= _ff_ffd_ord.z) { break; }
        vec3 r = _ff_ffd_pts[(i * _ff_ffd_ord.y + j) * _ff_ffd_ord.z + k].xyz;
        float bu = _ffd_bern(_ff_ffd_ord.x, i, tu);
        float bv = _ffd_bern(_ff_ffd_ord.y, j, tv);
        float bw = _ffd_bern(_ff_ffd_ord.z, k, tw);
        float du_b = _ffd_dbern(_ff_ffd_ord.x, i, tu) / wu;
        float dv_b = _ffd_dbern(_ff_ffd_ord.y, j, tv) / wv;
        float dw_b = _ffd_dbern(_ff_ffd_ord.z, k, tw) / ww;
        p += bu * bv * bw * r;
        du += du_b * bv * bw * r;
        dv += bu * dv_b * bw * r;
        dw += bu * bv * dw_b * r;
      }
    }
  }
  jac = mat3(du, dv, dw);
}
";

// ---------------------------------------------------------------------------
// Fragment

fn sampler_name(t: FFTarget) -> &'static str {
    match t {
        FFTarget::T1D => "sampler1D",
        FFTarget::T2D => "sampler2D",
        FFTarget::T3D => "sampler3D",
        FFTarget::Cube => "samplerCube",
        FFTarget::Rect => "sampler2DRect",
    }
}

fn sample_expr(u: &FFUnitKey, coord: &str) -> String {
    let s = format!("_ff_tex{}", u.unit);
    let bias = if u.lod_bias != 0.0 && !u.lod_bias.is_nan() && u.target != FFTarget::Rect {
        format!(", {}", f(u.lod_bias))
    } else {
        String::new()
    };
    if u.shadow {
        // Depth comparison: the result is a depth value (luminance/intensity/alpha per the depth texture mode).
        if u.target == FFTarget::Cube {
            return format!("vec4(texture({s}, vec4({coord}.xyz, {coord}.w)))");
        }
        let c = if u.target == FFTarget::T1D { format!("vec4({coord}.x, 0.0, {coord}.z, {coord}.w)") } else { coord.to_string() };
        return format!("vec4(textureProj({s}, {c}{bias}))");
    }
    if u.target == FFTarget::Cube {
        return format!("texture({s}, {coord}.xyz{bias})");
    }
    format!("textureProj({s}, {coord}{bias})")
}

fn sampler_decl(u: &FFUnitKey) -> String {
    let mut t = sampler_name(u.target).to_string();
    if u.shadow {
        t = match u.target {
            FFTarget::Rect => "sampler2DRectShadow".to_string(),
            FFTarget::Cube => "samplerCubeShadow".to_string(),
            _ => format!("{t}Shadow"),
        };
    }
    format!("layout(binding = {}) uniform {} _ff_tex{};", u.unit, t, u.unit)
}

/// Texture value converted to RGBA as the environment sees it (shadow results are depth values).
fn texel_expr(u: &FFUnitKey) -> String {
    let t = format!("t{}", u.unit);
    if !u.shadow {
        return t;
    }
    match u.format {
        TexFormatClass::A => format!("vec4(0.0, 0.0, 0.0, {t}.r)"),
        TexFormatClass::I => format!("vec4({t}.r)"),
        TexFormatClass::Rgb => format!("vec4({t}.r, 0.0, 0.0, 1.0)"),
        _ => format!("vec4(vec3({t}.r), 1.0)"),
    }
}

/// The generator state: `texelByUnit` of the TS module (converted texel of unit n, a `tN` variable declared
/// when sampled), reset per fragment shader.
#[derive(Default)]
struct Gen {
    texel_by_unit: IndexMap<i64, String>,
}

/// `texelExprByUnit` default.
const NO_TEXEL: &str = "vec4(0.0, 0.0, 0.0, 1.0)";

impl Gen {
    /// Fixed texture environment functions (GL 4.6 compatibility table 16.1).
    fn env_function(&self, u: &FFUnitKey, t: &str) -> Vec<String> {
        let cc = format!("gl_TextureEnvColor[{}]", u.unit);
        let mut l: Vec<String> = Vec::new();
        let mut set = |rgb: &str, a: &str| l.push(format!("  p = vec4({rgb}, {a});"));
        use TexFormatClass as F;
        let fmt = u.format;
        let lrgb = fmt == F::L || fmt == F::Rgb;
        match u.mode {
            GL_REPLACE => {
                if fmt == F::A {
                    set("p.rgb", &format!("{t}.a"));
                } else if lrgb {
                    set(&format!("{t}.rgb"), "p.a");
                } else {
                    set(&format!("{t}.rgb"), &format!("{t}.a"));
                }
            }
            GL_MODULATE => {
                if fmt == F::A {
                    set("p.rgb", &format!("p.a * {t}.a"));
                } else if lrgb {
                    set(&format!("p.rgb * {t}.rgb"), "p.a");
                } else {
                    set(&format!("p.rgb * {t}.rgb"), &format!("p.a * {t}.a"));
                }
            }
            GL_DECAL => {
                // Undefined for A, L, LA and I textures (the fragment is unchanged).
                if fmt == F::Rgb {
                    set(&format!("{t}.rgb"), "p.a");
                } else if fmt == F::Rgba {
                    set(&format!("mix(p.rgb, {t}.rgb, {t}.a)"), "p.a");
                }
            }
            GL_BLEND => {
                if fmt == F::A {
                    set("p.rgb", &format!("p.a * {t}.a"));
                } else if lrgb {
                    set(&format!("mix(p.rgb, {cc}.rgb, {t}.rgb)"), "p.a");
                } else if fmt == F::I {
                    set(&format!("mix(p.rgb, {cc}.rgb, {t}.rgb)"), &format!("mix(p.a, {cc}.a, {t}.a)"));
                } else {
                    set(&format!("mix(p.rgb, {cc}.rgb, {t}.rgb)"), &format!("p.a * {t}.a"));
                }
            }
            GL_ADD => {
                if fmt == F::A {
                    set("p.rgb", &format!("p.a * {t}.a"));
                } else if lrgb {
                    set(&format!("p.rgb + {t}.rgb"), "p.a");
                } else if fmt == F::I {
                    set(&format!("p.rgb + {t}.rgb"), &format!("p.a + {t}.a"));
                } else {
                    set(&format!("p.rgb + {t}.rgb"), &format!("p.a * {t}.a"));
                }
            }
            GL_COMBINE | GL_COMBINE4_NV => return self.combine(u),
            FF_COMBINE_UNIFORMS => return combine_from_uniforms(u),
            _ => {}
        }
        l.push("  p = clamp(p, 0.0, 1.0);".into());
        l
    }

    fn combine_source(&self, u: &FFUnitKey, src: Option<i64>) -> String {
        let by_unit = |n: i64| self.texel_by_unit.get(&n).cloned().unwrap_or_else(|| NO_TEXEL.to_string());
        let Some(src) = src else { return "p".into() };
        if src == GL_TEXTURE {
            return by_unit(u.unit);
        }
        if src >= GL_TEXTURE0 && src < GL_TEXTURE0 + 32 {
            return by_unit(src - GL_TEXTURE0);
        }
        match src {
            GL_CONSTANT => format!("gl_TextureEnvColor[{}]", u.unit),
            GL_PRIMARY_COLOR => "prim".into(),
            GL_PREVIOUS => "p".into(),
            GL_ZERO => "vec4(0.0)".into(),
            GL_ONE => "vec4(1.0)".into(),
            _ => "p".into(),
        }
    }

    fn combine(&self, u: &FFUnitKey) -> Vec<String> {
        let mut l: Vec<String> = Vec::new();
        // ATI_envmap_bumpmap: a bump unit leaves the fragment color unchanged.
        if u.combine_rgb == GL_BUMP_ENVMAP_ATI {
            return l;
        }
        let arg_rgb = |i: usize| -> String {
            let s = self.combine_source(u, u.src_rgb.get(i).copied());
            match u.operand_rgb.get(i).copied() {
                Some(GL_ONE_MINUS_SRC_COLOR) => format!("(vec3(1.0) - {s}.rgb)"),
                Some(GL_SRC_ALPHA) => format!("vec3({s}.a)"),
                Some(GL_ONE_MINUS_SRC_ALPHA) => format!("vec3(1.0 - {s}.a)"),
                _ => format!("{s}.rgb"),
            }
        };
        let arg_a = |i: usize| -> String {
            let s = self.combine_source(u, u.src_alpha.get(i).copied());
            if u.operand_alpha.get(i).copied() == Some(GL_ONE_MINUS_SRC_ALPHA) {
                format!("(1.0 - {s}.a)")
            } else {
                format!("{s}.a")
            }
        };
        // NV_texture_env_combine4: ADD / ADD_SIGNED of the products of the argument pairs.
        let four = u.mode == GL_COMBINE4_NV;
        let func = |mode: i64, a: &dyn Fn(usize) -> String, one: &str, half: &str| -> String {
            if four && mode == GL_ADD {
                return format!("{} * {} + {} * {}", a(0), a(1), a(2), a(3));
            }
            if four && mode == GL_ADD_SIGNED {
                return format!("{} * {} + {} * {} - {}", a(0), a(1), a(2), a(3), half);
            }
            match mode {
                GL_REPLACE => a(0),
                GL_MODULATE => format!("{} * {}", a(0), a(1)),
                GL_ADD => format!("{} + {}", a(0), a(1)),
                GL_ADD_SIGNED => format!("{} + {} - {}", a(0), a(1), half),
                GL_INTERPOLATE => format!("{} * {} + {} * ({} - {})", a(0), a(2), a(1), one, a(2)),
                GL_SUBTRACT => format!("{} - {}", a(0), a(1)),
                _ => a(0),
            }
        };
        let rgb;
        let alpha;
        // GL_DOT3_RGB(A)_EXT (EXT_texture_env_dot3): as the ARB functions, without the scale factors.
        let ext_dot3 = u.combine_rgb == GL_DOT3_RGB_EXT || u.combine_rgb == GL_DOT3_RGBA_EXT;
        let dot3rgba = u.combine_rgb == GL_DOT3_RGBA || u.combine_rgb == GL_DOT3_RGBA_EXT;
        if u.combine_rgb == GL_DOT3_RGB || dot3rgba || ext_dot3 {
            l.push(format!("  float dot3 = 4.0 * dot({} - vec3(0.5), {} - vec3(0.5));", arg_rgb(0), arg_rgb(1)));
            rgb = "vec3(dot3)".to_string();
            alpha = if dot3rgba { "dot3".to_string() } else { func(u.combine_alpha, &arg_a, "1.0", "0.5") };
        } else {
            rgb = func(u.combine_rgb, &arg_rgb, "vec3(1.0)", "vec3(0.5)");
            alpha = func(u.combine_alpha, &arg_a, "1.0", "0.5");
        }
        let rscale = if ext_dot3 { 1.0 } else { u.rgb_scale };
        let ascale = if ext_dot3 && dot3rgba {
            1.0
        } else if dot3rgba {
            u.rgb_scale
        } else {
            u.alpha_scale
        };
        l.push(format!("  p = clamp(vec4(({rgb}) * {}, ({alpha}) * {}), 0.0, 1.0);", f(rscale), f(ascale)));
        l
    }

    /// GL_NV_register_combiners (the fragment after the texture sampling): the general stages and the final stage as
    /// GLSL on the registers `_rc_s0` / `_rc_s1`, the output `p`. The texture environments, the color sum and the fog
    /// mixing are replaced (fog is the FOG input).
    fn combiner_lines(&self, c: &CombinerKey, k: &FFFragmentKey, pixel: bool, decls: &mut Vec<String>) -> Vec<String> {
        let tex = |n: u32| self.texel_by_unit.get(&i64::from(n)).cloned().unwrap_or_else(|| NO_TEXEL.to_string());
        let sec = if pixel { "_ff_rsec" } else { "gl_SecondaryColor" };
        let mut l: Vec<String> = vec![
            "  vec4 _rc_prim = prim;".into(),
            format!("  vec4 _rc_sec = {sec};"),
            "  vec4 _rc_s0 = vec4(0.0);".into(),
            "  vec4 _rc_s1 = vec4(0.0);".into(),
            format!("  vec4 _rc_g0 = {};", combiner_color(c.consts[0])),
            format!("  vec4 _rc_g1 = {};", combiner_color(c.consts[1])),
        ];
        if k.fog == 0 {
            l.push("  vec4 _rc_fog = vec4(0.0, 0.0, 0.0, 1.0);".into());
        } else {
            let fc = if pixel { "_ff_rfog" } else { "gl_FogFragCoord" };
            let cc = if k.fog_depth { format!("abs({fc})") } else { fc.to_string() };
            if k.fog == FOG_FUNC {
                decls.push(FOG_FUNC_HELPER.into());
            }
            let e = if k.fog == GL_LINEAR {
                format!("(gl_Fog.end - {cc}) * gl_Fog.scale")
            } else if k.fog == GL_EXP {
                format!("exp(-gl_Fog.density * {cc})")
            } else if k.fog == FOG_FUNC {
                format!("_ff_fogfunc_eval({cc})")
            } else {
                format!("exp(-(gl_Fog.density * {cc}) * (gl_Fog.density * {cc}))")
            };
            l.push(format!("  float fogf = clamp({e}, 0.0, 1.0);"));
            l.push("  vec4 _rc_fog = vec4(gl_Fog.color.rgb, fogf);".into());
        }
        let input = |v: &CombinerVar, k0: &str, k1: &str, fin: bool| -> String {
            combiner_input(v.input, k0, k1, &tex, fin, c.clamp).unwrap_or_else(|| "vec4(0.0)".into())
        };
        let sel_rgb = |e: &str, usage: u32| if usage == rc::ALPHA { format!("vec3(({e}).a)") } else { format!("({e}).rgb") };
        let sel_alpha = |e: &str, usage: u32| if usage == rc::BLUE { format!("({e}).b") } else { format!("({e}).a") };
        let out_scale = |x: &str, p: &CombinerPortion| {
            let scale = match p.scale {
                rc::SCALE_BY_TWO => 2.0f32,
                rc::SCALE_BY_FOUR => 4.0,
                rc::SCALE_BY_ONE_HALF => 0.5,
                _ => 1.0,
            };
            let bias = if p.bias == rc::BIAS_BY_NEGATIVE_ONE_HALF { " - 0.5" } else { "" };
            format!("clamp(({x}{bias}) * {scale:?}, -1.0, 1.0)")
        };
        for (si, st) in c.stages.iter().enumerate() {
            let (k0, k1) = match st.consts {
                Some(cs) => {
                    l.push(format!("  vec4 _rcs{si}_k0 = {};", combiner_color(cs[0])));
                    l.push(format!("  vec4 _rcs{si}_k1 = {};", combiner_color(cs[1])));
                    (format!("_rcs{si}_k0"), format!("_rcs{si}_k1"))
                }
                None => ("_rc_g0".to_string(), "_rc_g1".to_string()),
            };
            let names = ["A", "B", "C", "D"];
            for (i, n) in names.iter().enumerate() {
                let v = &st.rgb.vars[i];
                let e = sel_rgb(&input(v, &k0, &k1, false), v.usage);
                l.push(format!("  vec3 _rcs{si}_{n} = {};", combiner_map(v.mapping, &e)));
                let v = &st.alpha.vars[i];
                let e = sel_alpha(&input(v, &k0, &k1, false), v.usage);
                l.push(format!("  float _rcs{si}_a{n} = {};", combiner_map(v.mapping, &e)));
            }
            l.push(format!("  vec3 _rcs{si}_ab = _rcs{si}_A * _rcs{si}_B;"));
            l.push(format!("  vec3 _rcs{si}_cd = _rcs{si}_C * _rcs{si}_D;"));
            l.push(format!("  float _rcs{si}_aab = _rcs{si}_aA * _rcs{si}_aB;"));
            l.push(format!("  float _rcs{si}_acd = _rcs{si}_aC * _rcs{si}_aD;"));
            l.push(format!("  bool _rcs{si}_mux = _rc_s0.a >= 0.5;"));
            l.push(format!("  vec4 _rcs{si}_n0 = _rc_s0;"));
            l.push(format!("  vec4 _rcs{si}_n1 = _rc_s1;"));
            let p = &st.rgb;
            let rgb_outs = [
                (p.ab, if p.ab_dot { format!("vec3(dot(_rcs{si}_A, _rcs{si}_B))") } else { format!("_rcs{si}_ab") }),
                (p.cd, if p.cd_dot { format!("vec3(dot(_rcs{si}_C, _rcs{si}_D))") } else { format!("_rcs{si}_cd") }),
                (p.sum, if p.mux { format!("(_rcs{si}_mux ? _rcs{si}_cd : _rcs{si}_ab)") } else { format!("(_rcs{si}_ab + _rcs{si}_cd)") }),
            ];
            let q = &st.alpha;
            let alpha_outs = [
                (q.ab, format!("_rcs{si}_aab")),
                (q.cd, format!("_rcs{si}_acd")),
                (q.sum, if q.mux { format!("(_rcs{si}_mux ? _rcs{si}_acd : _rcs{si}_aab)") } else { format!("(_rcs{si}_aab + _rcs{si}_acd)") }),
            ];
            for (target, x) in rgb_outs {
                if let Some(reg) = out_reg(target, si) {
                    l.push(format!("  {reg}.rgb = {};", out_scale(&x, p)));
                }
            }
            for (target, x) in alpha_outs {
                if let Some(reg) = out_reg(target, si) {
                    l.push(format!("  {reg}.a = {};", out_scale(&x, q)));
                }
            }
            l.push(format!("  _rc_s0 = _rcs{si}_n0;"));
            l.push(format!("  _rc_s1 = _rcs{si}_n1;"));
        }
        // The final stage: E and F first (E*F is a pseudo input of the variables), then A..D and G.
        let fin = &c.finals;
        let e = sel_rgb(&input(&fin[4], "_rc_g0", "_rc_g1", true), fin[4].usage);
        l.push(format!("  vec3 _rcf_e = {};", combiner_map(fin[4].mapping, &e)));
        let f = sel_rgb(&input(&fin[5], "_rc_g0", "_rc_g1", true), fin[5].usage);
        l.push(format!("  vec3 _rcf_f = {};", combiner_map(fin[5].mapping, &f)));
        for (i, n) in ["A", "B", "C", "D"].iter().enumerate() {
            let v = &fin[i];
            let x = sel_rgb(&input(v, "_rc_g0", "_rc_g1", true), v.usage);
            l.push(format!("  vec3 _rcf_{n} = {};", combiner_map(v.mapping, &x)));
        }
        let g = sel_alpha(&input(&fin[6], "_rc_g0", "_rc_g1", true), fin[6].usage);
        l.push(format!("  float _rcf_g = {};", combiner_map(fin[6].mapping, &g)));
        l.push("  p = vec4(min(_rcf_A * _rcf_B + (vec3(1.0) - _rcf_A) * _rcf_C + _rcf_D, vec3(1.0)), _rcf_g);".into());
        l
    }

    fn fragment_parts(&mut self, k: &FFFragmentKey, pixel: bool) -> (Vec<String>, Vec<String>) {
        let mut decls: Vec<String> = Vec::new();
        let mut l: Vec<String> = Vec::new();
        l.push("  vec4 p = prim;".into());
        if k.global_alpha {
            decls.push("uniform float _ff_global_alpha;".into());
            l.push("  p.a = _ff_global_alpha;".into());
        }
        self.texel_by_unit = IndexMap::new();
        let mut sampled: Vec<&FFUnitKey> = k.units.iter().chain(k.extra_samples.iter()).collect();
        // ATI_envmap_bumpmap: bump units are sampled first, their target units at the perturbed coordinates.
        sampled.sort_by_key(|u| std::cmp::Reverse(u.bump.is_some()));
        let uniform_units: Vec<i64> = k.units.iter().filter(|u| u.mode == FF_COMBINE_UNIFORMS).map(|u| u.unit).collect();
        if !uniform_units.is_empty() {
            decls.push(COMBINE_UNIFORM_HELPERS.into());
            for n in &uniform_units {
                decls.push(format!("uniform vec4 {};", COMBINE_UNIFORMS.map(|s| format!("{s}{n}")).join(", ")));
            }
        }
        for (ui, u) in sampled.iter().enumerate() {
            decls.push(sampler_decl(u));
            let mut coord = if pixel {
                format!("_ff_rtex{}", u.unit)
            } else if u.coord_replace {
                "vec4(gl_PointCoord, 0.0, 1.0)".to_string()
            } else {
                format!("gl_TexCoord[{}]", u.unit)
            };
            let bump = sampled.iter().enumerate().find(|(bi, b)| *bi != ui && b.bump.as_ref().is_some_and(|x| x.target == u.unit));
            if let Some((_, b)) = bump {
                let bm = b.bump.as_ref().unwrap();
                let m = |i: usize| bm.matrix.get(i).map(|&x| f(x)).unwrap_or_else(|| "undefined".to_string());
                let bu = b.unit;
                coord = format!(
                    "({coord} + vec4(t{bu}.x * {} + t{bu}.y * {}, t{bu}.x * {} + t{bu}.y * {}, 0.0, 0.0))",
                    m(0),
                    m(1),
                    m(2),
                    m(3)
                );
            }
            l.push(format!("  vec4 t{} = {};", u.unit, sample_expr(u, &coord)));
            self.texel_by_unit.insert(u.unit, texel_expr(u));
        }
        if let Some(c) = &k.combiners {
            l.extend(self.combiner_lines(c, k, pixel, &mut decls));
            return (decls, l);
        }
        for u in &k.units {
            l.push(format!("  // texture unit {}", u.unit));
            l.push("  {".into());
            l.push(format!("    vec4 tex = {};", texel_expr(u)));
            l.extend(self.env_function(u, "tex").into_iter().map(|x| format!("  {x}")));
            l.push("  }".into());
        }
        if k.color_sum {
            l.push(format!(
                "  p.rgb = clamp(p.rgb + {}.rgb, 0.0, 1.0);",
                if pixel { "_ff_rsec" } else { "gl_SecondaryColor" }
            ));
        }
        if k.fog != 0 {
            let fc = if pixel { "_ff_rfog" } else { "gl_FogFragCoord" };
            let c = if k.fog_depth { format!("abs({fc})") } else { fc.to_string() };
            if k.fog == FOG_FUNC {
                decls.push(FOG_FUNC_HELPER.into());
            }
            let e = if k.fog == GL_LINEAR {
                format!("(gl_Fog.end - {c}) * gl_Fog.scale")
            } else if k.fog == GL_EXP {
                format!("exp(-gl_Fog.density * {c})")
            } else if k.fog == FOG_FUNC {
                format!("_ff_fogfunc_eval({c})")
            } else {
                format!("exp(-(gl_Fog.density * {c}) * (gl_Fog.density * {c}))")
            };
            l.push(format!("  float fogf = clamp({e}, 0.0, 1.0);"));
            l.push("  p.rgb = mix(gl_Fog.color.rgb, p.rgb, fogf);".into());
        }
        (decls, l)
    }
}

// ---------------------------------------------------------------------------
// GL_COMBINE from uniforms

/// The uniforms of a uniform-driven combiner unit `n` (`_ff_crgbN`, ...): the RGB and alpha sources (xyz) with the
/// function (w), the RGB and alpha operands (xyz) with the scale (w); see [`combine_uniform_values`].
const COMBINE_UNIFORMS: [&str; 4] = ["_ff_crgb", "_ff_calpha", "_ff_orgb", "_ff_oalpha"];

/// Source codes of the combiner uniforms (GL_PREVIOUS is 0).
const COMBINE_SOURCES: [i64; 6] = [GL_PREVIOUS, GL_TEXTURE, GL_CONSTANT, GL_PRIMARY_COLOR, GL_ZERO, GL_ONE];
/// Function codes: the functions [`Gen::combine`] knows (others act as GL_REPLACE there, code 0 here).
const COMBINE_FUNCTIONS: [i64; 6] = [GL_REPLACE, GL_MODULATE, GL_ADD, GL_ADD_SIGNED, GL_INTERPOLATE, GL_SUBTRACT];
/// Function codes of the dot products (after [`COMBINE_FUNCTIONS`]).
const COMBINE_DOT3_RGB: f32 = 6.0;
const COMBINE_DOT3_RGBA: f32 = 7.0;

/// The combiner of [`Gen::combine`] with every choice made at run time: sources, operands and functions select
/// by their codes (exact small integers in float uniforms).
const COMBINE_UNIFORM_HELPERS: &str = "\
vec4 _ff_csrc(float s, vec4 t, vec4 p, vec4 prim, vec4 c) {
  return s == 1.0 ? t : s == 2.0 ? c : s == 3.0 ? prim : s == 4.0 ? vec4(0.0) : s == 5.0 ? vec4(1.0) : p;
}
vec3 _ff_cop(float o, vec4 v) {
  return o == 1.0 ? vec3(1.0) - v.rgb : o == 2.0 ? vec3(v.a) : o == 3.0 ? vec3(1.0 - v.a) : v.rgb;
}
float _ff_copa(float o, vec4 v) {
  return o == 1.0 ? 1.0 - v.a : v.a;
}
vec3 _ff_cfn(float f, vec3 a0, vec3 a1, vec3 a2) {
  return f == 1.0 ? a0 * a1 : f == 2.0 ? a0 + a1 : f == 3.0 ? a0 + a1 - vec3(0.5) : f == 4.0 ? a0 * a2 + a1 * (vec3(1.0) - a2) : f == 5.0 ? a0 - a1 : a0;
}
float _ff_cfna(float f, float a0, float a1, float a2) {
  return f == 1.0 ? a0 * a1 : f == 2.0 ? a0 + a1 : f == 3.0 ? a0 + a1 - 0.5 : f == 4.0 ? a0 * a2 + a1 * (1.0 - a2) : f == 5.0 ? a0 - a1 : a0;
}";

/// The combiner of a [`FF_COMBINE_UNIFORMS`] unit (in its unit block: `tex` is its texel, `p` the previous color).
fn combine_from_uniforms(u: &FFUnitKey) -> Vec<String> {
    let n = u.unit;
    let [crgb, calpha, orgb, oalpha] = COMBINE_UNIFORMS.map(|s| format!("{s}{n}"));
    let cc = format!("gl_TextureEnvColor[{n}]");
    let mut l: Vec<String> = Vec::new();
    for (i, c) in ["x", "y", "z"].iter().enumerate() {
        l.push(format!("  vec3 r{i} = _ff_cop({orgb}.{c}, _ff_csrc({crgb}.{c}, tex, p, prim, {cc}));"));
        l.push(format!("  float a{i} = _ff_copa({oalpha}.{c}, _ff_csrc({calpha}.{c}, tex, p, prim, {cc}));"));
    }
    l.push("  vec3 rgb;".into());
    l.push(format!("  float alpha = _ff_cfna({calpha}.w, a0, a1, a2);"));
    l.push(format!("  if ({crgb}.w >= {}) {{", f(COMBINE_DOT3_RGB.into())));
    l.push("    float dot3 = 4.0 * dot(r0 - vec3(0.5), r1 - vec3(0.5));".into());
    l.push("    rgb = vec3(dot3);".into());
    l.push(format!("    if ({crgb}.w == {}) alpha = dot3;", f(COMBINE_DOT3_RGBA.into())));
    l.push("  } else {".into());
    l.push(format!("    rgb = _ff_cfn({crgb}.w, r0, r1, r2);"));
    l.push("  }".into());
    l.push(format!("  p = clamp(vec4(rgb * {orgb}.w, alpha * {oalpha}.w), 0.0, 1.0);"));
    l
}

/// Whether [`Gen::combine`] of unit `u` can run from uniforms: GL_COMBINE (not COMBINE4_NV or a bump unit) whose
/// sources are not other units' textures (crossbar sources decide which units the shader samples).
fn combine_from_uniforms_ok(u: &FFUnitKey) -> bool {
    u.mode == GL_COMBINE
        && u.combine_rgb != GL_BUMP_ENVMAP_ATI
        && u.bump.is_none()
        && u.src_rgb.iter().chain(&u.src_alpha).all(|s| COMBINE_SOURCES.contains(s))
}

/// The key of the shader serving the fragment state `k`: its GL_COMBINE units become [`FF_COMBINE_UNIFORMS`]
/// units without combiner state, whose values [`combine_uniform_values`] gives. Combiner states differing only
/// there share a shader (applications and tests that walk many combiner states do not compile one each).
pub fn uniform_combine_key(k: &FFFragmentKey) -> FFFragmentKey {
    let mut out = k.clone();
    if out.units.iter().any(|u| u.bump.is_some()) || !out.extra_samples.is_empty() {
        return out;
    }
    for u in &mut out.units {
        if combine_from_uniforms_ok(u) {
            u.mode = FF_COMBINE_UNIFORMS;
            u.combine_rgb = 0;
            u.combine_alpha = 0;
            u.src_rgb.clear();
            u.src_alpha.clear();
            u.operand_rgb.clear();
            u.operand_alpha.clear();
            u.rgb_scale = 0.0;
            u.alpha_scale = 0.0;
        }
    }
    out
}

/// The values of the combiner uniforms ([`COMBINE_UNIFORMS`] order) of a unit of the state that
/// [`uniform_combine_key`] made a [`FF_COMBINE_UNIFORMS`] unit (the unit as in the state's own key).
pub fn combine_uniform_values(u: &FFUnitKey) -> [[f32; 4]; 4] {
    let code = |list: &[i64], v: Option<&i64>| v.and_then(|v| list.iter().position(|x| x == v)).unwrap_or(0) as f32;
    let src = |v: &[i64], i: usize| code(&COMBINE_SOURCES, v.get(i));
    let op_rgb = |i: usize| code(&[0, GL_ONE_MINUS_SRC_COLOR, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA], u.operand_rgb.get(i));
    let op_alpha = |i: usize| code(&[0, GL_ONE_MINUS_SRC_ALPHA], u.operand_alpha.get(i));
    // The scales and dot products of `Gen::combine`.
    let ext_dot3 = u.combine_rgb == GL_DOT3_RGB_EXT || u.combine_rgb == GL_DOT3_RGBA_EXT;
    let dot3rgba = u.combine_rgb == GL_DOT3_RGBA || u.combine_rgb == GL_DOT3_RGBA_EXT;
    let rgb_fn = if dot3rgba {
        COMBINE_DOT3_RGBA
    } else if u.combine_rgb == GL_DOT3_RGB || ext_dot3 {
        COMBINE_DOT3_RGB
    } else {
        code(&COMBINE_FUNCTIONS, Some(&u.combine_rgb))
    };
    let rscale = if ext_dot3 { 1.0 } else { u.rgb_scale };
    let ascale = if ext_dot3 && dot3rgba {
        1.0
    } else if dot3rgba {
        u.rgb_scale
    } else {
        u.alpha_scale
    };
    [
        [src(&u.src_rgb, 0), src(&u.src_rgb, 1), src(&u.src_rgb, 2), rgb_fn],
        [src(&u.src_alpha, 0), src(&u.src_alpha, 1), src(&u.src_alpha, 2), code(&COMBINE_FUNCTIONS, Some(&u.combine_alpha))],
        [op_rgb(0), op_rgb(1), op_rgb(2), rscale as f32],
        [op_alpha(0), op_alpha(1), op_alpha(2), ascale as f32],
    ]
}

/// The uniform names of [`combine_uniform_values`] for unit `n`.
pub fn combine_uniform_names(n: i64) -> [String; 4] {
    COMBINE_UNIFORMS.map(|s| format!("{s}{n}"))
}

pub fn ff_fragment_shader(k: &FFFragmentKey) -> String {
    let (decls, body) = Gen::default().fragment_parts(k, false);
    format!(
        "#version 460 compatibility\n// fixed-function fragment processing\n{}\nvoid main() {{\n  vec4 prim = gl_Color;\n{}\n  gl_FragColor = p;\n}}\n",
        decls.join("\n"),
        body.join("\n")
    )
}

/// `GL_FOG_FUNC_SGIS` (SGIS_fog_function): the fog mode of the piecewise linear fog function.
const FOG_FUNC: i64 = 0x812A;

/// GL_NV_register_combiners tokens (values of the registry).
pub mod rc {
    pub const COMBINER0: u32 = 0x8550;
    pub const VARIABLE_A: u32 = 0x8523;
    pub const VARIABLE_G: u32 = 0x8529;
    pub const CONSTANT_COLOR0: u32 = 0x852A;
    pub const CONSTANT_COLOR1: u32 = 0x852B;
    pub const PRIMARY_COLOR: u32 = 0x852C;
    pub const SECONDARY_COLOR: u32 = 0x852D;
    pub const SPARE0: u32 = 0x852E;
    pub const SPARE1: u32 = 0x852F;
    pub const DISCARD: u32 = 0x8530;
    pub const E_TIMES_F: u32 = 0x8531;
    pub const SPARE0_PLUS_SECONDARY_COLOR: u32 = 0x8532;
    pub const UNSIGNED_IDENTITY: u32 = 0x8536;
    pub const UNSIGNED_INVERT: u32 = 0x8537;
    pub const EXPAND_NORMAL: u32 = 0x8538;
    pub const EXPAND_NEGATE: u32 = 0x8539;
    pub const HALF_BIAS_NORMAL: u32 = 0x853A;
    pub const HALF_BIAS_NEGATE: u32 = 0x853B;
    pub const SIGNED_IDENTITY: u32 = 0x853C;
    pub const SIGNED_NEGATE: u32 = 0x853D;
    pub const SCALE_BY_TWO: u32 = 0x853E;
    pub const SCALE_BY_FOUR: u32 = 0x853F;
    pub const SCALE_BY_ONE_HALF: u32 = 0x8540;
    pub const BIAS_BY_NEGATIVE_ONE_HALF: u32 = 0x8541;
    pub const NONE: u32 = 0;
    pub const ZERO: u32 = 0;
    pub const FOG: u32 = 0x0B60;
    pub const TEXTURE0: u32 = 0x84C0;
    pub const RGB: u32 = 0x1907;
    pub const ALPHA: u32 = 0x1906;
    pub const BLUE: u32 = 0x1905;
}

/// The register (`_rcs{si}_n0` / `_rcs{si}_n1`) a combiner output writes, `None` for DISCARD.
fn out_reg(target: u32, si: usize) -> Option<String> {
    match target {
        rc::SPARE0 => Some(format!("_rcs{si}_n0")),
        rc::SPARE1 => Some(format!("_rcs{si}_n1")),
        _ => None,
    }
}

/// The GLSL of a combiner input mapping applied to `x` (a float or vec3 expression).
fn combiner_map(mapping: u32, x: &str) -> String {
    match mapping {
        rc::UNSIGNED_INVERT => format!("(1.0 - clamp({x}, 0.0, 1.0))"),
        rc::EXPAND_NORMAL => format!("(2.0 * max({x}, 0.0) - 1.0)"),
        rc::EXPAND_NEGATE => format!("(1.0 - 2.0 * max({x}, 0.0))"),
        rc::HALF_BIAS_NORMAL => format!("(max({x}, 0.0) - 0.5)"),
        rc::HALF_BIAS_NEGATE => format!("(0.5 - max({x}, 0.0))"),
        rc::SIGNED_IDENTITY => format!("({x})"),
        rc::SIGNED_NEGATE => format!("(-({x}))"),
        _ => format!("max({x}, 0.0)"),
    }
}

/// The GLSL vec4 of a combiner constant color (the bits of its floats).
fn combiner_color(bits: [u32; 4]) -> String {
    let c: Vec<String> = bits.iter().map(|&b| format!("{:?}", f32::from_bits(b))).collect();
    format!("vec4({}, {}, {}, {})", c[0], c[1], c[2], c[3])
}

/// The GLSL of a combiner variable's input (a vec4 expression) for the stage with constant colors `k0`, `k1` (the
/// final stage passes its global ones). `tex` is the texel of a texture unit, `final_stage` enables the final-only
/// pseudo inputs.
fn combiner_input(input: u32, k0: &str, k1: &str, tex: &dyn Fn(u32) -> String, final_stage: bool, clamp: bool) -> Option<String> {
    Some(match input {
        rc::PRIMARY_COLOR => "_rc_prim".into(),
        rc::SECONDARY_COLOR => "_rc_sec".into(),
        rc::SPARE0 => "_rc_s0".into(),
        rc::SPARE1 => "_rc_s1".into(),
        rc::CONSTANT_COLOR0 => k0.into(),
        rc::CONSTANT_COLOR1 => k1.into(),
        rc::FOG => "_rc_fog".into(),
        rc::ZERO => "vec4(0.0)".into(),
        rc::E_TIMES_F if final_stage => "vec4(_rcf_e * _rcf_f, 0.0)".into(),
        rc::SPARE0_PLUS_SECONDARY_COLOR if final_stage => {
            if clamp {
                "clamp(_rc_s0 + _rc_sec, 0.0, 1.0)".into()
            } else {
                "(_rc_s0 + _rc_sec)".into()
            }
        }
        t if (rc::TEXTURE0..rc::TEXTURE0 + 32).contains(&t) => tex(t - rc::TEXTURE0),
        _ => return None,
    })
}

/// GL_SGIS_fog_function: the points `_ff_fogfunc` (eye distance, factor) of `_ff_fogfunc_n` entries, joined piecewise
/// linearly; the factor is constant beyond the first and last point.
const FOG_FUNC_HELPER: &str = "uniform int _ff_fogfunc_n;
uniform vec2 _ff_fogfunc[32];
float _ff_fogfunc_eval(float c) {
  if (c <= _ff_fogfunc[0].x) { return _ff_fogfunc[0].y; }
  for (int i = 1; i < 32; i++) {
    if (i >= _ff_fogfunc_n) { break; }
    if (c <= _ff_fogfunc[i].x) {
      float t = (c - _ff_fogfunc[i - 1].x) / (_ff_fogfunc[i].x - _ff_fogfunc[i - 1].x);
      return mix(_ff_fogfunc[i - 1].y, _ff_fogfunc[i].y, t);
    }
  }
  return _ff_fogfunc[_ff_fogfunc_n - 1].y;
}
";

/// Fixed-function texturing, color sum and fog of pixel rectangle fragments (glDrawPixels / glCopyPixels /
/// glBitmap, GL 4.6 compatibility 14.7 / 16 / 17): `vec4 _ff_pixel(vec4 prim)`. The fragments carry the
/// current raster position's texture coordinates (uniforms _ff_rtexN), secondary color (_ff_rsec) and fog
/// coordinate (_ff_rfog).
pub fn ff_pixel_function(k: &FFFragmentKey) -> String {
    let (decls, body) = Gen::default().fragment_parts(k, true);
    let mut units: Vec<i64> = Vec::new();
    for u in k.units.iter().chain(k.extra_samples.iter()) {
        if !units.contains(&u.unit) {
            units.push(u.unit);
        }
    }
    let rtex: Vec<String> = units.iter().map(|u| format!("uniform vec4 _ff_rtex{u};")).collect();
    format!(
        "{}\n{}\nuniform vec4 _ff_rsec;\nuniform float _ff_rfog;\nvec4 _ff_pixel(vec4 prim) {{\n{}\n  return p;\n}}\n",
        decls.join("\n"),
        rtex.join("\n"),
        body.join("\n")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn combine_unit(n: i64, rgb: i64, src_rgb: Vec<i64>) -> FFUnitKey {
        FFUnitKey {
            unit: n,
            target: FFTarget::T2D,
            shadow: false,
            format: TexFormatClass::Rgba,
            mode: GL_COMBINE,
            combine_rgb: rgb,
            combine_alpha: GL_MODULATE,
            src_rgb,
            src_alpha: vec![GL_TEXTURE, GL_PREVIOUS, GL_CONSTANT],
            operand_rgb: vec![0x0300, GL_ONE_MINUS_SRC_COLOR, GL_SRC_ALPHA],
            operand_alpha: vec![GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA],
            rgb_scale: 2.0,
            alpha_scale: 4.0,
            lod_bias: 0.0,
            bump: None,
            coord_replace: false,
        }
    }

    fn key(units: Vec<FFUnitKey>) -> FFFragmentKey {
        FFFragmentKey { units, extra_samples: vec![], color_sum: false, fog: 0, fog_depth: true, global_alpha: false, combiners: None }
    }

    #[test]
    fn combiner_states_share_a_uniform_key() {
        let a = key(vec![combine_unit(0, GL_ADD, vec![GL_TEXTURE, GL_PREVIOUS, GL_CONSTANT])]);
        let mut b = key(vec![combine_unit(0, GL_INTERPOLATE, vec![GL_PRIMARY_COLOR, GL_ONE, GL_TEXTURE])]);
        b.units[0].rgb_scale = 1.0;
        let (ka, kb) = (uniform_combine_key(&a), uniform_combine_key(&b));
        assert_eq!(ka, kb);
        assert_eq!(ka.units[0].mode, FF_COMBINE_UNIFORMS);
        let fs = ff_fragment_shader(&ka);
        assert!(fs.contains("uniform vec4 _ff_crgb0, _ff_calpha0, _ff_orgb0, _ff_oalpha0;"), "{fs}");
        assert!(fs.contains("_ff_cfn(_ff_crgb0.w, r0, r1, r2)"), "{fs}");
        assert_eq!(combine_uniform_names(0), ["_ff_crgb0", "_ff_calpha0", "_ff_orgb0", "_ff_oalpha0"].map(String::from));
    }

    #[test]
    fn geometry_deformation_replaces_the_vertex_and_normal() {
        let k = FFVertexKey { lighting: true, lights: vec![], two_side: false, local_viewer: false, separate_specular: false, color_material: None, normalize: false, rescale_normal: false, tex_coords: vec![], fog_coord: false, fog_distance: None, point_attenuation: false, vertex_materials: None, blend: Default::default(), deform_geom: true, deform_tex: false };
        let vs = ff_vertex_shader(&k);
        assert!(vs.contains("uniform vec4 _ff_ffd_pts[64];"), "{vs}");
        assert!(vs.contains("_ffd_eval(gl_Vertex.xyz, _ff_dp, _ff_dj);"), "{vs}");
        let body = vs.split("void main()").nth(1).unwrap();
        // Only the deformation preamble reads gl_Vertex / gl_Normal; the rest uses the deformed values.
        assert_eq!(body.matches("gl_Vertex").count(), 3, "{body}");
        assert!(body.contains("_ff_nrm") && body.contains("_ff_pos"));
        let plain = FFVertexKey { deform_geom: false, ..k };
        assert!(!ff_vertex_shader(&plain).contains("_ffd_eval"));
    }

    #[test]
    fn lit_secondary_color_alpha_is_one() {
        let k = FFVertexKey { lighting: true, lights: vec![], two_side: false, local_viewer: false, separate_specular: true, color_material: None, normalize: false, rescale_normal: false, tex_coords: vec![], fog_coord: false, fog_distance: None, point_attenuation: false, vertex_materials: None, blend: Default::default(), deform_geom: false, deform_tex: false };
        let vs = ff_vertex_shader(&k);
        assert!(vs.contains("gl_FrontSecondaryColor = vec4(f_spec, 1.0);"), "{vs}");
        let single = ff_vertex_shader(&FFVertexKey { separate_specular: false, ..k });
        assert!(single.contains("gl_FrontSecondaryColor = vec4(0.0, 0.0, 0.0, 1.0);"), "{single}");
    }

    #[test]
    fn register_combiners_replace_the_texture_environment() {
        let var = |input, usage| CombinerVar { input, mapping: rc::UNSIGNED_IDENTITY, usage };
        let portion = |vars: [CombinerVar; 4], sum| CombinerPortion { vars, ab: rc::DISCARD, cd: rc::DISCARD, sum, scale: rc::NONE, bias: rc::NONE, ab_dot: false, cd_dot: false, mux: false };
        let rgb = portion([var(rc::PRIMARY_COLOR, rc::RGB), var(rc::TEXTURE0, rc::RGB), var(rc::ZERO, rc::RGB), var(rc::ZERO, rc::RGB)], rc::SPARE0);
        let alpha = portion([var(rc::PRIMARY_COLOR, rc::ALPHA), var(rc::TEXTURE0, rc::ALPHA), var(rc::ZERO, rc::ALPHA), var(rc::ZERO, rc::ALPHA)], rc::SPARE0);
        let fin = [var(rc::FOG, rc::ALPHA), var(rc::SPARE0_PLUS_SECONDARY_COLOR, rc::RGB), var(rc::FOG, rc::RGB), var(rc::ZERO, rc::RGB), var(rc::ZERO, rc::RGB), var(rc::ZERO, rc::RGB), var(rc::SPARE0, rc::ALPHA)];
        let c = CombinerKey { stages: vec![CombinerStage { rgb, alpha, consts: None }], finals: fin, consts: [[0; 4]; 2], clamp: true };
        let mut k = key(vec![]);
        k.combiners = Some(c);
        let fs = ff_fragment_shader(&k);
        assert!(fs.contains("vec3 _rcs0_A = max((_rc_prim).rgb, 0.0);"), "{fs}");
        assert!(fs.contains("_rcs0_n0.rgb = clamp(((_rcs0_ab + _rcs0_cd)) * 1.0, -1.0, 1.0);"), "{fs}");
        assert!(fs.contains("p = vec4(min(_rcf_A * _rcf_B"), "{fs}");
        assert!(fs.contains("clamp(_rc_s0 + _rc_sec, 0.0, 1.0)"), "{fs}");
        assert!(!fs.contains("texture("), "the sampled texture is an input only through t0: {fs}");
    }

    #[test]
    fn fog_function_shader_evaluates_the_points() {
        let mut k = key(vec![]);
        k.fog = FOG_FUNC;
        let fs = ff_fragment_shader(&k);
        assert!(fs.contains("uniform vec2 _ff_fogfunc[32];"), "{fs}");
        assert!(fs.contains("uniform int _ff_fogfunc_n;"), "{fs}");
        assert!(fs.contains("_ff_fogfunc_eval("), "{fs}");
        k.fog = GL_LINEAR;
        assert!(!ff_fragment_shader(&k).contains("_ff_fogfunc"));
    }

    #[test]
    fn other_units_keep_their_shaders() {
        // Crossbar sources (other units' textures), COMBINE4_NV and the fixed functions stay in the key.
        let crossbar = key(vec![combine_unit(0, GL_ADD, vec![GL_TEXTURE0 + 1, GL_PREVIOUS])]);
        assert_eq!(uniform_combine_key(&crossbar), crossbar);
        let mut four = combine_unit(0, GL_ADD, vec![GL_TEXTURE, GL_ZERO, GL_ONE, GL_PREVIOUS]);
        four.mode = GL_COMBINE4_NV;
        let four = key(vec![four]);
        assert_eq!(uniform_combine_key(&four), four);
        let mut modulate = combine_unit(0, GL_ADD, vec![]);
        modulate.mode = GL_MODULATE;
        let modulate = key(vec![modulate]);
        assert_eq!(uniform_combine_key(&modulate), modulate);
    }

    #[test]
    fn combiner_values() {
        let u = combine_unit(3, GL_INTERPOLATE, vec![GL_TEXTURE, GL_PREVIOUS, GL_CONSTANT]);
        assert_eq!(
            combine_uniform_values(&u),
            [[1.0, 0.0, 2.0, 4.0], [1.0, 0.0, 2.0, 1.0], [0.0, 1.0, 2.0, 2.0], [0.0, 1.0, 0.0, 4.0]]
        );
        // Dot products: EXT_texture_env_dot3 ignores the scales; DOT3_RGBA scales alpha by the RGB scale.
        let ext = combine_unit(0, GL_DOT3_RGBA_EXT, vec![GL_PRIMARY_COLOR]);
        let v = combine_uniform_values(&ext);
        assert_eq!((v[0][0], v[0][1], v[0][3], v[2][3], v[3][3]), (3.0, 0.0, COMBINE_DOT3_RGBA, 1.0, 1.0));
        let arb = combine_uniform_values(&combine_unit(0, GL_DOT3_RGBA, vec![]));
        assert_eq!((arb[0][3], arb[2][3], arb[3][3]), (COMBINE_DOT3_RGBA, 2.0, 2.0));
        let rgb = combine_uniform_values(&combine_unit(0, GL_DOT3_RGB, vec![]));
        assert_eq!((rgb[0][3], rgb[2][3], rgb[3][3]), (COMBINE_DOT3_RGB, 2.0, 4.0));
    }
}
