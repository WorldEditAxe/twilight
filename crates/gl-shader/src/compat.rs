//! Compatibility profile GLSL built-ins (port of `src/glsl/compat.ts`; GLSL 1.10 - 4.60 compatibility,
//! GL_ARB_compatibility): the built-in vertex attributes, the built-in uniform state and the legacy varyings.
//!
//! The translator declares one of these the first time a shader references it:
//!  - attributes become vertex inputs whose data comes from a conventional array slot
//!    (InterfaceVar.builtinSlot -> AttributeInfo.slot; the slots are FF_ATTRIB in gl/objects.ts);
//!  - uniforms become members of the default uniform block marked `builtin` (no location, GL lists
//!    them as active uniforms) that the context fills from the fixed-function state at draw time;
//!  - legacy varyings become interface variables marked `legacy` (matched by name, undefined rather
//!    than a link error when the other stage does not declare them).
//!
//! The TS record tables become functions (a `GType` holds `Rc`s and cannot live in a `static`); the `*_names`
//! lists give the TS (object key) iteration order.

use crate::types::*;
use std::rc::Rc;

/// Built-in constants of the compatibility profile (GLSL 1.20 §7.4), in TS order.
pub const COMPAT_CONSTANTS: [(&str, i64); 4] =
    [("gl_MaxLights", 8), ("gl_MaxClipPlanes", 8), ("gl_MaxTextureUnits", 8), ("gl_MaxTextureCoords", 8)];

pub fn compat_constant(name: &str) -> Option<i64> {
    COMPAT_CONSTANTS.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
}

/// GL_MAX_VERTEX_ATTRIBS: generic vertex attributes 0..31. The conventional arrays of the compatibility profile follow
/// them in a vertex array object's slots (FF_ATTRIB in gl/objects.ts).
pub const GENERIC_VERTEX_ATTRIBS: u32 = 32;
const CV: u32 = GENERIC_VERTEX_ATTRIBS;

fn v4() -> GType {
    vec(ScalarKind::Float, 4)
}
fn v3() -> GType {
    vec(ScalarKind::Float, 3)
}
fn m4() -> GType {
    mat(4, 4, false, false)
}

/// Conventional attribute slots (FF_ATTRIB in gl/objects.ts): (name, type, slot) in TS order.
pub fn compat_attribute_slots() -> Vec<(String, GType, u32)> {
    let mut v = vec![
        ("gl_Vertex".to_string(), v4(), 0),
        ("gl_Color".to_string(), v4(), CV),
        ("gl_SecondaryColor".to_string(), v4(), CV + 1),
        ("gl_Normal".to_string(), v3(), CV + 2),
        ("gl_FogCoord".to_string(), FLOAT, CV + 3),
        ("gl_WeightARB".to_string(), v4(), CV + 16),
        ("gl_MatrixIndexARB".to_string(), v4(), CV + 17),
    ];
    for i in 0..8 {
        v.push((format!("gl_MultiTexCoord{i}"), v4(), CV + 4 + i));
    }
    v
}

/// `COMPAT_ATTRIBUTE_SLOTS[name]`.
pub fn compat_attribute_slot(name: &str) -> Option<(GType, u32)> {
    compat_attribute_slots().into_iter().find(|(n, _, _)| n == name).map(|(_, t, s)| (t, s))
}

fn f(name: &str, ty: GType) -> StructField {
    StructField { name: name.to_string(), ty, precision: None }
}

/// Names of the built-in uniform structure types, in TS order.
pub const COMPAT_STRUCT_NAMES: [&str; 7] = [
    "gl_PointParameters",
    "gl_MaterialParameters",
    "gl_LightSourceParameters",
    "gl_LightModelParameters",
    "gl_LightModelProducts",
    "gl_LightProducts",
    "gl_FogParameters",
];

/// Built-in uniform structure types (GLSL 1.20 §7.5): the members of `COMPAT_STRUCTS[name]`.
pub fn compat_struct_fields(name: &str) -> Option<Vec<StructField>> {
    Some(match name {
        "gl_PointParameters" => [
            "size",
            "sizeMin",
            "sizeMax",
            "fadeThresholdSize",
            "distanceConstantAttenuation",
            "distanceLinearAttenuation",
            "distanceQuadraticAttenuation",
        ]
        .iter()
        .map(|n| f(n, FLOAT))
        .collect(),
        "gl_MaterialParameters" => {
            vec![f("emission", v4()), f("ambient", v4()), f("diffuse", v4()), f("specular", v4()), f("shininess", FLOAT)]
        }
        "gl_LightSourceParameters" => vec![
            f("ambient", v4()),
            f("diffuse", v4()),
            f("specular", v4()),
            f("position", v4()),
            f("halfVector", v4()),
            f("spotDirection", v3()),
            f("spotExponent", FLOAT),
            f("spotCutoff", FLOAT),
            f("spotCosCutoff", FLOAT),
            f("constantAttenuation", FLOAT),
            f("linearAttenuation", FLOAT),
            f("quadraticAttenuation", FLOAT),
        ],
        "gl_LightModelParameters" => vec![f("ambient", v4())],
        "gl_LightModelProducts" => vec![f("sceneColor", v4())],
        "gl_LightProducts" => vec![f("ambient", v4()), f("diffuse", v4()), f("specular", v4())],
        "gl_FogParameters" => vec![f("color", v4()), f("density", FLOAT), f("start", FLOAT), f("end", FLOAT), f("scale", FLOAT)],
        _ => return None,
    })
}

/// `compatStructType(name)`: the structure type, or None.
pub fn compat_struct_type(name: &str) -> Option<GType> {
    compat_struct_fields(name).map(|fields| GType::Struct(Rc::new(StructType { name: name.to_string(), fields })))
}

fn arr(of: GType, n: i64) -> GType {
    GType::array(of, n)
}
fn st(name: &str) -> GType {
    compat_struct_type(name).unwrap()
}

const MATRIX_SUFFIXES: [&str; 4] = ["", "Inverse", "Transpose", "InverseTranspose"];
const MATRIX_BASES: [&str; 3] = ["gl_ModelViewMatrix", "gl_ProjectionMatrix", "gl_ModelViewProjectionMatrix"];

/// Built-in uniform names (GLSL 1.20 §7.5) in TS (object key) order.
pub fn compat_uniform_names() -> Vec<String> {
    let mut v: Vec<String> = [
        "gl_NormalMatrix",
        "gl_NormalScale",
        "gl_ClipPlane",
        "gl_Point",
        "gl_FrontMaterial",
        "gl_BackMaterial",
        "gl_LightSource",
        "gl_LightModel",
        "gl_FrontLightModelProduct",
        "gl_BackLightModelProduct",
        "gl_FrontLightProduct",
        "gl_BackLightProduct",
        "gl_TextureEnvColor",
        "gl_EyePlaneS",
        "gl_EyePlaneT",
        "gl_EyePlaneR",
        "gl_EyePlaneQ",
        "gl_ObjectPlaneS",
        "gl_ObjectPlaneT",
        "gl_ObjectPlaneR",
        "gl_ObjectPlaneQ",
        "gl_Fog",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    for m in MATRIX_BASES {
        for sfx in MATRIX_SUFFIXES {
            v.push(format!("{m}{sfx}"));
        }
    }
    for sfx in MATRIX_SUFFIXES {
        v.push(format!("gl_TextureMatrix{sfx}"));
    }
    v
}

/// Built-in uniforms (GLSL 1.20 §7.5) and their types: `COMPAT_UNIFORMS[name]()`.
pub fn compat_uniform(name: &str) -> Option<GType> {
    Some(match name {
        "gl_NormalMatrix" => mat(3, 3, false, false),
        "gl_NormalScale" => FLOAT,
        "gl_ClipPlane" => arr(v4(), 8),
        "gl_Point" => st("gl_PointParameters"),
        "gl_FrontMaterial" | "gl_BackMaterial" => st("gl_MaterialParameters"),
        "gl_LightSource" => arr(st("gl_LightSourceParameters"), 8),
        "gl_LightModel" => st("gl_LightModelParameters"),
        "gl_FrontLightModelProduct" | "gl_BackLightModelProduct" => st("gl_LightModelProducts"),
        "gl_FrontLightProduct" | "gl_BackLightProduct" => arr(st("gl_LightProducts"), 8),
        "gl_TextureEnvColor" => arr(v4(), 8),
        "gl_EyePlaneS" | "gl_EyePlaneT" | "gl_EyePlaneR" | "gl_EyePlaneQ" => arr(v4(), 8),
        "gl_ObjectPlaneS" | "gl_ObjectPlaneT" | "gl_ObjectPlaneR" | "gl_ObjectPlaneQ" => arr(v4(), 8),
        "gl_Fog" => st("gl_FogParameters"),
        _ => {
            for sfx in MATRIX_SUFFIXES {
                if name == format!("gl_TextureMatrix{sfx}") {
                    return Some(arr(m4(), 8));
                }
                for m in MATRIX_BASES {
                    if name == format!("{m}{sfx}") {
                        return Some(m4());
                    }
                }
            }
            return None;
        }
    })
}

/// Vertex shader legacy outputs (besides gl_TexCoord[] and gl_ClipVertex), in TS order.
pub fn compat_vertex_outputs() -> Vec<(&'static str, GType)> {
    vec![
        ("gl_FrontColor", v4()),
        ("gl_BackColor", v4()),
        ("gl_FrontSecondaryColor", v4()),
        ("gl_BackSecondaryColor", v4()),
        ("gl_FogFragCoord", FLOAT),
    ]
}

pub fn compat_vertex_output(name: &str) -> Option<GType> {
    compat_vertex_outputs().into_iter().find(|(n, _)| *n == name).map(|(_, t)| t)
}

/// Fragment shader legacy inputs (besides gl_TexCoord[]): gl_Color/gl_SecondaryColor select the front or back color.
pub fn compat_fragment_inputs() -> Vec<(&'static str, GType)> {
    vec![("gl_Color", v4()), ("gl_SecondaryColor", v4()), ("gl_FogFragCoord", FLOAT)]
}

pub fn compat_fragment_input(name: &str) -> Option<GType> {
    compat_fragment_inputs().into_iter().find(|(n, _)| *n == name).map(|(_, t)| t)
}

/// Legacy color varyings: flat shaded with glShadeModel(GL_FLAT) unless an interpolation qualifier is given.
pub const LEGACY_COLOR_VARYINGS: [&str; 4] = ["gl_FrontColor", "gl_BackColor", "gl_FrontSecondaryColor", "gl_BackSecondaryColor"];

pub fn is_legacy_color_varying(name: &str) -> bool {
    LEGACY_COLOR_VARYINGS.contains(&name)
}

/// Header flag (draw header a.w): select gl_BackColor / gl_BackSecondaryColor for back faces.
pub const HDR_FLAG_TWO_SIDE: i32 = 1 << 20;
/// Header flag: clamp the legacy color outputs of the vertex stage to [0, 1] (GL_CLAMP_VERTEX_COLOR).
pub const HDR_FLAG_CLAMP_VERTEX_COLOR: i32 = 1 << 21;
/// Header flag: clamp fragment color outputs to [0, 1] (GL_CLAMP_FRAGMENT_COLOR).
pub const HDR_FLAG_CLAMP_FRAGMENT_COLOR: i32 = 1 << 22;
