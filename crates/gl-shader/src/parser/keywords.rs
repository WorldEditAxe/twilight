//! Parser keyword, qualifier and operator tables built at load time. Port of `src/glsl/parser/keywords.ts`.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use crate::fx::FxBuildHasher;

/// The tables are only searched, once per token or more: the Fx hash costs a fraction of the default one.
type Set = HashSet<String, FxBuildHasher>;

fn w(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_string).collect()
}
fn set(words: &[&str]) -> Set {
    words.iter().map(|s| s.to_string()).collect()
}
fn samplers(prefixes: &[&str], dims: &str) -> Vec<String> {
    prefixes.iter().flat_map(|p| w(dims).into_iter().map(move |d| format!("{}sampler{}", p, d))).collect()
}
fn images(prefixes: &[&str], dims: &str) -> Vec<String> {
    prefixes.iter().flat_map(|p| w(dims).into_iter().map(move |d| format!("{}image{}", p, d))).collect()
}
fn vecs(p: &str) -> Vec<String> {
    ["2", "3", "4"].iter().map(|n| format!("{}{}", p, n)).collect()
}

/// Layout qualifiers that take `= integer` (GLSL 4.60 section 4.4): writing them without a value is an error.
pub static VALUED_LAYOUTS: LazyLock<Set> = LazyLock::new(|| {
    set(&[
        "location", "component", "index", "binding", "offset", "align", "set", "xfb_buffer", "xfb_offset", "xfb_stride", "max_vertices",
        "invocations", "vertices", "local_size_x", "local_size_y", "local_size_z", "stream",
    ])
});

pub static STORAGE: LazyLock<Set> =
    LazyLock::new(|| set(&["const", "in", "out", "inout", "uniform", "buffer", "shared", "attribute", "varying"]));
pub static AUX: LazyLock<Set> = LazyLock::new(|| set(&["centroid", "sample", "patch"]));
pub static INTERP: LazyLock<Set> = LazyLock::new(|| set(&["smooth", "flat", "noperspective"]));
pub static MEMORY: LazyLock<Set> = LazyLock::new(|| set(&["coherent", "volatile", "restrict", "readonly", "writeonly"]));
pub static PRECISION: LazyLock<Set> = LazyLock::new(|| set(&["highp", "mediump", "lowp"]));
pub static RESERVED: LazyLock<Set> = LazyLock::new(|| {
    set(&[
        "common", "partition", "active", "asm", "class", "union", "enum", "typedef", "template", "this", "resource", "goto", "inline",
        "noinline", "public", "static", "extern", "external", "interface", "long", "short", "half", "fixed", "unsigned", "superp", "input",
        "output", "hvec2", "hvec3", "hvec4", "fvec2", "fvec3", "fvec4", "filter", "sizeof", "cast", "namespace", "using", "sampler3DRect",
    ])
});

/// Desktop GLSL keywords (and built-in type names) by the version that introduced them (GLSL 4.60 section 3.6).
pub static KEYWORD_VERSION: LazyLock<HashMap<String, u32, FxBuildHasher>> = LazyLock::new(|| {
    let mut m: HashMap<String, u32, FxBuildHasher> = HashMap::default();
    let mut add = |v: u32, words: Vec<String>| {
        for x in words {
            m.insert(x, v);
        }
    };
    add(
        110,
        w("attribute const uniform varying break continue do for while if else in out inout float int void bool true false discard return struct \
           vec2 vec3 vec4 bvec2 bvec3 bvec4 ivec2 ivec3 ivec4 mat2 mat3 mat4 sampler1D sampler2D sampler3D samplerCube sampler1DShadow sampler2DShadow"),
    );
    add(120, w("invariant centroid mat2x2 mat2x3 mat2x4 mat3x2 mat3x3 mat3x4 mat4x2 mat4x3 mat4x4"));
    let mut v130 = w("uint uvec2 uvec3 uvec4 switch case default flat smooth noperspective lowp mediump highp precision \
                      sampler1DArray sampler2DArray sampler1DArrayShadow sampler2DArrayShadow samplerCubeShadow");
    v130.extend(samplers(&["i", "u"], "1D 2D 3D Cube 1DArray 2DArray"));
    add(130, v130);
    let mut v140 = w("layout sampler2DRect sampler2DRectShadow samplerBuffer");
    v140.extend(samplers(&["i", "u"], "2DRect Buffer"));
    add(140, v140);
    add(150, samplers(&["", "i", "u"], "2DMS 2DMSArray"));
    let mut v400 = w("patch sample subroutine precise double dvec2 dvec3 dvec4 dmat2 dmat3 dmat4 dmat2x2 dmat2x3 dmat2x4 dmat3x2 dmat3x3 dmat3x4 \
                      dmat4x2 dmat4x3 dmat4x4 samplerCubeArrayShadow");
    v400.extend(samplers(&["", "i", "u"], "CubeArray"));
    add(400, v400);
    let mut v420 = w("coherent volatile restrict readonly writeonly atomic_uint");
    v420.extend(images(&["", "i", "u"], "1D 2D 3D 2DRect Cube Buffer 1DArray 2DArray CubeArray 2DMS 2DMSArray"));
    add(420, v420);
    add(430, w("buffer shared"));
    m
});

pub static RESERVED_130: LazyLock<Set> = LazyLock::new(|| {
    let mut s = set(&["double", "dvec2", "dvec3", "dvec4", "volatile", "sampler2DRect", "sampler2DRectShadow", "samplerBuffer"]);
    s.extend(images(&["", "i", "u"], "1D 2D 3D Cube 1DArray 2DArray Buffer"));
    s.extend(set(&["image1DShadow", "image2DShadow", "image1DArrayShadow", "image2DArrayShadow"]));
    s
});

/// OpenGL ES Shading Language words that are not identifiers, by version: keywords and words reserved for future
/// use (ESSL 1.00 section 3.7, ESSL 3.00 / 3.10 / 3.20 section 3.8). Type names enabled by an extension are parsed as
/// types before this applies.
pub struct EsWords {
    pub v100: Set,
    pub v300: Set,
    pub v310: Set,
    pub v320: Set,
}

impl EsWords {
    /// TS `ES_WORDS[version]` (only 100, 300, 310 and 320 exist).
    pub fn get(&self, version: u32) -> Option<&Set> {
        match version {
            100 => Some(&self.v100),
            300 => Some(&self.v300),
            310 => Some(&self.v310),
            320 => Some(&self.v320),
            _ => None,
        }
    }
}

pub static ES_WORDS: LazyLock<EsWords> = LazyLock::new(|| {
    let mut v100: Vec<String> = w("attribute const uniform varying break continue do for while if else in out inout float int void bool true false \
                                    lowp mediump highp precision invariant discard return mat2 mat3 mat4 sampler2D samplerCube struct");
    v100.extend(vecs("vec"));
    v100.extend(vecs("ivec"));
    v100.extend(vecs("bvec"));
    // reserved
    v100.extend(w("asm class union enum typedef template this packed goto switch default inline noinline volatile public static extern external \
                   interface flat long short double half fixed unsigned superp input output sampler1D sampler3D sampler1DShadow sampler2DShadow \
                   sampler2DRect sampler3DRect sampler2DRectShadow sizeof cast namespace using"));
    v100.extend(vecs("hvec"));
    v100.extend(vecs("dvec"));
    v100.extend(vecs("fvec"));

    let mut common300: Vec<String> = w("const uniform layout centroid flat smooth break continue do for while switch case default if else in out inout \
                                        float int void bool true false invariant discard return uint lowp mediump highp precision struct");
    common300.extend(vecs("vec"));
    common300.extend(vecs("ivec"));
    common300.extend(vecs("bvec"));
    common300.extend(vecs("uvec"));
    common300.extend(w("mat2 mat3 mat4"));
    for c in ["2", "3", "4"] {
        for r in ["2", "3", "4"] {
            common300.push(format!("mat{}x{}", c, r));
        }
    }
    common300.extend(w("sampler2DShadow samplerCubeShadow sampler2DArrayShadow"));
    common300.extend(samplers(&["", "i", "u"], "2D 3D Cube 2DArray"));
    // reserved
    common300.extend(w("attribute varying noperspective patch sample subroutine common partition active asm class union enum typedef template this \
                        resource goto inline noinline public static extern external interface long short double half fixed unsigned superp input \
                        output filter sizeof cast namespace using sampler3DRect sampler1DShadow sampler1DArrayShadow sampler2DRectShadow"));
    common300.extend(vecs("hvec"));
    common300.extend(vecs("dvec"));
    common300.extend(vecs("fvec"));
    common300.extend(samplers(&["", "i", "u"], "1D 1DArray 2DRect"));

    let all = ["", "i", "u"];
    let mut v300: Set = common300.iter().cloned().collect();
    v300.extend(w("coherent volatile restrict readonly writeonly atomic_uint"));
    v300.extend(images(&all, "1D 2D 3D Cube 1DArray 2DArray Buffer"));
    v300.extend(samplers(&all, "Buffer 2DMS 2DMSArray"));
    let mut v310: Set = common300.iter().cloned().collect();
    v310.extend(w("buffer shared coherent volatile restrict readonly writeonly atomic_uint"));
    v310.extend(images(&all, "1D 2D 3D Cube 1DArray 2DArray Buffer"));
    v310.extend(samplers(&all, "Buffer 2DMS 2DMSArray CubeArray"));
    v310.insert("samplerCubeArrayShadow".to_string());
    let mut v320 = v310.clone();
    v320.insert("precise".to_string());
    v320.extend(images(&all, "CubeArray"));
    EsWords { v100: v100.into_iter().collect(), v300, v310, v320 }
});

/// The types of ESSL 1.00 (and of its extensions: OES_EGL_image_external, OES_texture_3D, EXT_shadow_samplers).
pub static ES100_TYPES: LazyLock<Set> = LazyLock::new(|| {
    set(&[
        "void", "bool", "int", "float", "vec2", "vec3", "vec4", "bvec2", "bvec3", "bvec4", "ivec2", "ivec3", "ivec4", "mat2", "mat3", "mat4",
        "sampler2D", "samplerCube", "samplerExternalOES", "sampler3D", "sampler2DShadow",
    ])
});
pub static ASSIGN_OPS: LazyLock<Set> =
    LazyLock::new(|| set(&["=", "+=", "-=", "*=", "/=", "%=", "<<=", ">>=", "&=", "|=", "^="]));

/// Binary operator precedence (higher binds tighter).
pub fn binary_prec(op: &str) -> Option<u8> {
    Some(match op {
        "||" => 1,
        "^^" => 2,
        "&&" => 3,
        "|" => 4,
        "^" => 5,
        "&" => 6,
        "==" | "!=" => 7,
        "<" | ">" | "<=" | ">=" => 8,
        "<<" | ">>" => 9,
        "+" | "-" => 10,
        "*" | "/" | "%" => 11,
        _ => return None,
    })
}
