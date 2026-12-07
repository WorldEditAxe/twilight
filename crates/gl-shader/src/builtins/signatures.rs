//! Builtin signatures: overload tables, extension gating, legacy texture names, overload matching.
//! Ports `src/glsl/builtins/signatures.ts`.
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use crate::subgroup::is_subgroup_function;
use crate::translator::symbols::EV;
use crate::types::{conversion_cost, mat, type_equals, vec, GType, ScalarKind, BOOL, DOUBLE, FLOAT, INT, INT64, UINT, UINT64, VOID};

/// Width used to map buffer textures (samplerBuffer) onto 2D textures.
pub const BUFFER_TEXTURE_WIDTH: i64 = 4096;

// ---------------------------------------------------------------------------
// Signature matching for the generic math builtins.
//
// Tokens: F/I/U/B/D = genType of float/int/uint/bool/double (scalar or vector, shared size N),
// vF/vI/vU/vB/vD = vector-only genType, f/i/u/b/d = scalar, v2/v3/v4 = float vectors, u2 = uvec2,
// dv3 = dvec3, M/DM = matrix (any), Q/DQ = square matrix, oF/oI/oU/oD = out parameter of genType.

/// `Sig`: return token and argument tokens.
#[derive(Clone, Debug)]
pub struct Sig {
    pub ret: String,
    pub args: Vec<String>,
}

fn sig(s: &str) -> Sig {
    let (ret, args) = match s.split_once(':') {
        Some((r, a)) => (r, a),
        None => (s, ""),
    };
    Sig { ret: ret.to_string(), args: if args.is_empty() { Vec::new() } else { args.split(',').map(String::from).collect() } }
}

struct Tables {
    sigs: HashMap<String, Vec<Sig>>,
    ext_builtins: HashMap<String, Vec<&'static str>>,
}

impl Tables {
    fn def(&mut self, names: &str, sigs: &[&str]) {
        for n in names.split(' ') {
            self.sigs.insert(n.to_string(), sigs.iter().map(|s| sig(s)).collect());
        }
    }
    /// `def(name, ...SIGS[name].map(spelling), ...extra)`.
    fn def_extend(&mut self, name: &str, extra: &[&str]) {
        let mut all: Vec<String> = self.sigs.get(name).map(|v| v.iter().map(|s| format!("{}:{}", s.ret, s.args.join(","))).collect()).unwrap_or_default();
        all.extend(extra.iter().map(|s| s.to_string()));
        let v: Vec<Sig> = all.iter().map(|s| sig(s)).collect();
        self.sigs.insert(name.to_string(), v);
    }
    fn ext_functions(&mut self, exts: &[&'static str], names: &str) {
        for n in names.split(' ') {
            self.ext_builtins.insert(n.to_string(), exts.to_vec());
        }
    }
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let mut t = Tables { sigs: HashMap::new(), ext_builtins: HashMap::new() };
    t.def("radians degrees sin cos tan asin acos sinh cosh tanh asinh acosh atanh exp log exp2 log2", &["F:F"]);
    t.def("sqrt inversesqrt floor trunc round roundEven ceil fract", &["F:F", "D:D"]);
    t.def("atan", &["F:F,F", "F:F"]);
    t.def("pow", &["F:F,F"]);
    t.def("abs sign", &["F:F", "I:I", "D:D"]);
    t.def("mod", &["F:F,F", "F:F,f", "D:D,D", "D:D,d"]);
    t.def("modf", &["F:F,oF", "D:D,oD"]);
    t.def("min max", &["F:F,F", "F:F,f", "I:I,I", "I:I,i", "U:U,U", "U:U,u", "D:D,D", "D:D,d"]);
    t.def("clamp", &["F:F,F,F", "F:F,f,f", "I:I,I,I", "I:I,i,i", "U:U,U,U", "U:U,u,u", "D:D,D,D", "D:D,d,d"]);
    t.def("mix", &["F:F,F,F", "F:F,F,f", "F:F,F,B", "I:I,I,B", "U:U,U,B", "B:B,B,B", "D:D,D,D", "D:D,D,d", "D:D,D,B"]);
    t.def("step", &["F:F,F", "F:f,F", "D:D,D", "D:d,D"]);
    t.def("smoothstep", &["F:F,F,F", "F:f,f,F", "D:D,D,D", "D:d,d,D"]);
    t.def("isnan isinf", &["B:F", "B:D"]);
    t.def("floatBitsToInt", &["I:F"]);
    t.def("floatBitsToUint", &["U:F"]);
    t.def("intBitsToFloat", &["F:I"]);
    t.def("uintBitsToFloat", &["F:U"]);
    t.def("fma", &["F:F,F,F", "D:D,D,D"]);
    t.def("frexp", &["F:F,oI", "D:D,oI"]);
    t.def("ldexp", &["F:F,I", "D:D,I"]);
    t.def("packUnorm2x16 packSnorm2x16 packHalf2x16", &["u:v2"]);
    t.def("packUnorm4x8 packSnorm4x8", &["u:v4"]);
    t.def("unpackUnorm2x16 unpackSnorm2x16 unpackHalf2x16", &["v2:u"]);
    t.def("unpackUnorm4x8 unpackSnorm4x8", &["v4:u"]);
    t.def("packDouble2x32", &["d:u2"]);
    t.def("unpackDouble2x32", &["u2:d"]);
    t.def("length", &["f:F", "d:D"]);
    t.def("distance", &["f:F,F", "d:D,D"]);
    t.def("dot", &["f:F,F", "d:D,D"]);
    t.def("cross", &["v3:v3,v3", "dv3:dv3,dv3"]);
    t.def("normalize", &["F:F", "D:D"]);
    t.def("faceforward", &["F:F,F,F", "D:D,D,D"]);
    t.def("reflect", &["F:F,F", "D:D,D"]);
    t.def("refract", &["F:F,F,f", "D:D,D,d"]);
    t.def("matrixCompMult", &["M:M,M", "DM:DM,DM"]);
    t.def("outerProduct", &["M:vF,wF", "DM:vD,wD"]);
    t.def("transpose", &["M:M", "DM:DM"]);
    t.def("determinant", &["f:Q", "d:DQ"]);
    t.def("inverse", &["Q:Q", "DQ:DQ"]);
    t.def("lessThan lessThanEqual greaterThan greaterThanEqual", &["vB:vF,vF", "vB:vI,vI", "vB:vU,vU", "vB:vD,vD"]);
    t.def("equal notEqual", &["vB:vF,vF", "vB:vI,vI", "vB:vU,vU", "vB:vB,vB", "vB:vD,vD"]);
    t.def("any all", &["b:vB"]);
    t.def("not", &["vB:vB"]);
    // ARB_shader_group_vote / GLSL 4.60: evaluated with a subgroup of one invocation.
    t.def(
        "anyInvocation allInvocations allInvocationsEqual anyInvocationARB allInvocationsARB allInvocationsEqualARB anyInvocationEXT allInvocationsEXT allInvocationsEqualEXT",
        &["b:b"],
    );
    t.def("uaddCarry usubBorrow", &["U:U,U,oU"]);
    t.def("umulExtended", &["void:U,U,oU,oU"]);
    t.def("imulExtended", &["void:I,I,oI,oI"]);
    t.def("bitfieldExtract", &["I:I,i,i", "U:U,i,i"]);
    t.def("bitfieldInsert", &["I:I,I,i,i", "U:U,U,i,i"]);
    t.def("bitfieldReverse", &["I:I", "U:U"]);
    t.def("bitCount findLSB findMSB", &["I:I", "I:U"]);
    t.def("dFdx dFdy dFdxFine dFdyFine dFdxCoarse dFdyCoarse fwidth fwidthFine fwidthCoarse", &["F:F"]);
    t.def("interpolateAtCentroid", &["F:F"]);
    t.def("interpolateAtSample", &["F:F,i"]);
    t.def("interpolateAtOffset", &["F:F,v2"]);
    // GL_ARB_gpu_shader_int64 (X / x = int64_t genType / scalar, Y / y = uint64_t).
    t.def_extend("abs", &["X:X"]);
    t.def_extend("sign", &["X:X"]);
    t.def_extend("min", &["X:X,X", "X:X,x", "Y:Y,Y", "Y:Y,y"]);
    t.def_extend("max", &["X:X,X", "X:X,x", "Y:Y,Y", "Y:Y,y"]);
    t.def_extend("clamp", &["X:X,X,X", "X:X,x,x", "Y:Y,Y,Y", "Y:Y,y,y"]);
    t.def_extend("mix", &["X:X,X,B", "Y:Y,Y,B"]);
    for n in ["lessThan", "lessThanEqual", "greaterThan", "greaterThanEqual", "equal", "notEqual"] {
        t.def_extend(n, &["vB:vX,vX", "vB:vY,vY"]);
    }
    t.def("doubleBitsToInt64", &["X:D"]);
    t.def("doubleBitsToUint64", &["Y:D"]);
    t.def("int64BitsToDouble", &["D:X"]);
    t.def("uint64BitsToDouble", &["D:Y"]);
    t.def("packInt2x32", &["x:i2"]);
    t.def("packUint2x32", &["y:u2"]);
    t.def("unpackInt2x32", &["i2:x"]);
    t.def("unpackUint2x32", &["u2:y"]);
    t.ext_functions(
        &["GL_ARB_gpu_shader_int64", "GL_AMD_gpu_shader_int64"],
        "doubleBitsToInt64 doubleBitsToUint64 int64BitsToDouble uint64BitsToDouble packInt2x32 packUint2x32 unpackInt2x32 unpackUint2x32",
    );
    // GL_AMD_shader_trinary_minmax.
    t.def("min3 max3 mid3", &["F:F,F,F", "I:I,I,I", "U:U,U,U"]);
    t.ext_functions(&["GL_AMD_shader_trinary_minmax"], "min3 max3 mid3");
    // GL_ARB_shader_clock: a counter of the invocation (monotonic, as the extension requires; WGSL has no clock).
    t.def("clockARB", &["y:"]);
    t.def("clock2x32ARB", &["u2:"]);
    t.ext_functions(&["GL_ARB_shader_clock"], "clockARB clock2x32ARB");
    // GL_EXT_shader_clock / GL_EXT_shader_realtime_clock: the same counter (monotonic within the invocation).
    t.def("clock2x32EXT", &["u2:"]);
    t.ext_functions(&["GL_EXT_shader_clock"], "clock2x32EXT");
    t.def("clockRealtimeEXT", &["y:"]);
    t.def("clockRealtime2x32EXT", &["u2:"]);
    t.ext_functions(&["GL_EXT_shader_realtime_clock"], "clockRealtimeEXT clockRealtime2x32EXT");
    // GL_EXT_demote_to_helper_invocation.
    t.def("helperInvocationEXT", &["b:"]);
    t.ext_functions(&["GL_EXT_demote_to_helper_invocation"], "helperInvocationEXT");
    // GL_ARB_shader_ballot (WGSL subgroups).
    t.def("ballotARB", &["y:b"]);
    t.def("readInvocationARB", &["F:F,u", "I:I,u", "U:U,u"]);
    t.def("readFirstInvocationARB", &["F:F", "I:I", "U:U"]);
    t.ext_functions(&["GL_ARB_shader_ballot"], "ballotARB readInvocationARB readFirstInvocationARB");
    // GL_AMD_gpu_shader_half_float: f16vec2 bits (other built-ins: their float overloads, see emitBuiltinCall).
    t.def("packFloat2x16", &["u:h2"]);
    t.def("unpackFloat2x16", &["h2:u"]);
    t.ext_functions(&["GL_AMD_gpu_shader_half_float"], "packFloat2x16 unpackFloat2x16");
    // GL_INTEL_shader_integer_functions2 (64-bit overloads: with GL_ARB_gpu_shader_int64, whose types they need).
    t.def("countLeadingZeros countTrailingZeros", &["U:U"]);
    t.def("absoluteDifference", &["U:U,U", "U:I,I", "Y:Y,Y", "Y:X,X"]);
    t.def("addSaturate subtractSaturate average averageRounded", &["U:U,U", "I:I,I", "Y:Y,Y", "X:X,X"]);
    t.def("multiply32x16", &["U:U,U", "I:I,I"]);
    t.ext_functions(
        &["GL_INTEL_shader_integer_functions2"],
        "countLeadingZeros countTrailingZeros absoluteDifference addSaturate subtractSaturate average averageRounded multiply32x16",
    );
    t.def("noise1", &["f:F"]);
    t.def("noise2", &["v2:F"]);
    t.def("noise3", &["v3:F"]);
    t.def("noise4", &["v4:F"]);
    t
});

/// Overloads of a generic math builtin (`SIGS[name]`).
pub fn sigs_of(name: &str) -> Option<&'static [Sig]> {
    TABLES.sigs.get(name).map(|v| v.as_slice())
}

/// Built-in functions of GLSL extensions: in GLSL sources they exist only while one of the extensions is enabled
/// (otherwise the name is an ordinary identifier). `EXT_BUILTINS[name]`.
pub fn ext_builtin(name: &str) -> Option<&'static [&'static str]> {
    TABLES.ext_builtins.get(name).map(|v| v.as_slice())
}

/// Built-ins with their own genF16Type overloads (not computed through the float ones).
pub static HALF_NATIVE: &[&str] = &["packFloat2x16", "unpackFloat2x16"];

static SPECIAL_BASE: &[&str] = &[
    "atomicAdd", "atomicMin", "atomicMax", "atomicAnd", "atomicOr", "atomicXor", "atomicExchange", "atomicCompSwap",
    "atomicCounterIncrement", "atomicCounterDecrement", "atomicCounter", "atomicCounterAdd", "atomicCounterSubtract",
    "atomicCounterMin", "atomicCounterMax", "atomicCounterAnd", "atomicCounterOr", "atomicCounterXor",
    "atomicCounterExchange", "atomicCounterCompSwap",
    // GL_ARB_shader_atomic_counter_ops spellings.
    "atomicCounterAddARB", "atomicCounterSubtractARB", "atomicCounterMinARB", "atomicCounterMaxARB", "atomicCounterAndARB", "atomicCounterOrARB",
    "atomicCounterXorARB", "atomicCounterExchangeARB", "atomicCounterCompSwapARB",
    "barrier", "memoryBarrier", "memoryBarrierAtomicCounter", "memoryBarrierBuffer", "memoryBarrierShared",
    "memoryBarrierImage", "groupMemoryBarrier",
    "texture", "textureProj", "textureLod", "textureOffset", "textureProjOffset", "textureLodOffset", "textureProjLod",
    "textureProjLodOffset", "textureGrad", "textureGradOffset", "textureProjGrad", "textureProjGradOffset",
    "texelFetch", "texelFetchOffset", "textureSize", "textureQueryLevels", "textureQueryLod", "textureQueryLOD", "textureSamples",
    "textureGather", "textureGatherOffset", "textureGatherOffsets",
    "imageLoad", "imageStore", "imageSize", "imageSamples", "imageAtomicAdd", "imageAtomicMin", "imageAtomicMax",
    "imageAtomicAnd", "imageAtomicOr", "imageAtomicXor", "imageAtomicExchange", "imageAtomicCompSwap",
    // GL_EXT_shader_image_load_store.
    "imageAtomicIncWrap", "imageAtomicDecWrap",
    // (Internal: SPIR-V's OpAtomicLoad of a texel.)
    "imageAtomicLoadSPV",
    // (Internal: SPIR-V's 64-bit image atomics: the word of a texel and whether the access is valid.)
    "imageTexelWordsSPV",
    "EmitVertex", "EndPrimitive", "EmitStreamVertex", "EndStreamPrimitive", "textureSamplesIdenticalEXT",
    // ARB_fragment_shader_interlock / NV_fragment_shader_interlock / INTEL_fragment_shader_ordering
    "beginInvocationInterlockARB", "endInvocationInterlockARB", "beginInvocationInterlockNV", "endInvocationInterlockNV",
    "beginFragmentShaderOrderingINTEL",
    // ARB_sparse_texture2 / ARB_sparse_texture_clamp
    "sparseTexelsResidentARB", "textureClampARB", "textureOffsetClampARB", "textureGradClampARB", "textureGradOffsetClampARB",
];

/// ARB_sparse_texture2 / ARB_sparse_texture_clamp lookups returning a residency code: the lookup they extend and the
/// index of the `out texel` argument (before optional bias / component arguments) for 2D-style samplers.
pub static SPARSE_LOOKUPS: &[(&str, &str, i64)] = &[
    ("sparseTextureARB", "texture", 2), ("sparseTextureLodARB", "textureLod", 3),
    ("sparseTextureOffsetARB", "textureOffset", 3), ("sparseTexelFetchARB", "texelFetch", 3),
    ("sparseTexelFetchOffsetARB", "texelFetchOffset", 4), ("sparseTextureLodOffsetARB", "textureLodOffset", 4),
    ("sparseTextureGradARB", "textureGrad", 4), ("sparseTextureGradOffsetARB", "textureGradOffset", 5),
    ("sparseTextureGatherARB", "textureGather", 2), ("sparseTextureGatherOffsetARB", "textureGatherOffset", 3),
    ("sparseTextureGatherOffsetsARB", "textureGatherOffsets", 3), ("sparseImageLoadARB", "imageLoad", 2),
    ("sparseTextureClampARB", "textureClampARB", 3), ("sparseTextureOffsetClampARB", "textureOffsetClampARB", 4),
    ("sparseTextureGradClampARB", "textureGradClampARB", 5), ("sparseTextureGradOffsetClampARB", "textureGradOffsetClampARB", 6),
];

/// `SPARSE_LOOKUPS[name]`: `(base, out)`.
pub fn sparse_lookup(name: &str) -> Option<(&'static str, i64)> {
    SPARSE_LOOKUPS.iter().find(|(n, _, _)| *n == name).map(|(_, b, o)| (*b, *o))
}

/// `legacyTextureFunction` result: modern equivalent and whether the result is a shadow comparison returned as a vec4
/// (GLSL 1.20 §8.7: shadow* return vec4).
#[derive(Clone, Copy, Debug)]
pub struct LegacyTexture {
    pub modern: &'static str,
    pub shadow: bool,
}

struct Legacy {
    map: HashMap<String, LegacyTexture>,
    /// `GPU_SHADER4_TEXTURES`: legacy texture function names that only GL_EXT_gpu_shader4 provides.
    gpu_shader4: HashSet<String>,
}

/// GLSL 1.10-1.20 texture functions (still available in the compatibility profile) and
/// GL_ARB_shader_texture_lod / GL_ARB_texture_rectangle spellings.
static LEGACY: LazyLock<Legacy> = LazyLock::new(|| {
    let mut m: HashMap<String, LegacyTexture> = HashMap::new();
    let mut gs4: HashSet<String> = HashSet::new();
    let lt = |modern: &'static str| LegacyTexture { modern, shadow: false };
    let ls = |modern: &'static str| LegacyTexture { modern, shadow: true };
    for d in ["1D", "2D", "3D", "Cube", "2DRect"] {
        m.insert(format!("texture{d}"), lt("texture"));
        if d != "Cube" {
            m.insert(format!("texture{d}Proj"), lt("textureProj"));
        }
        if d != "2DRect" {
            m.insert(format!("texture{d}Lod"), lt("textureLod"));
        }
        if d != "Cube" && d != "2DRect" {
            m.insert(format!("texture{d}ProjLod"), lt("textureProjLod"));
        }
        m.insert(format!("texture{d}GradARB"), lt("textureGrad"));
        if d != "Cube" {
            m.insert(format!("texture{d}ProjGradARB"), lt("textureProjGrad"));
        }
        if d != "2DRect" && d != "3D" && d != "Cube" {
            m.insert(format!("texture{d}LodARB"), lt("textureLod"));
        }
    }
    m.insert("textureCubeLodARB".into(), lt("textureLod"));
    m.insert("texture2DLodARB".into(), lt("textureLod"));
    m.insert("texture1DProjLodARB".into(), lt("textureProjLod"));
    m.insert("texture2DProjLodARB".into(), lt("textureProjLod"));
    m.insert("texture3DProjLodARB".into(), lt("textureProjLod"));
    m.insert("texture3DLodARB".into(), lt("textureLod"));
    for d in ["1D", "2D", "2DRect"] {
        m.insert(format!("shadow{d}"), ls("texture"));
        m.insert(format!("shadow{d}Proj"), ls("textureProj"));
        if d != "2DRect" {
            m.insert(format!("shadow{d}Lod"), ls("textureLod"));
            m.insert(format!("shadow{d}ProjLod"), ls("textureProjLod"));
            m.insert(format!("shadow{d}LodARB"), ls("textureLod"));
            m.insert(format!("shadow{d}ProjLodARB"), ls("textureProjLod"));
        }
        m.insert(format!("shadow{d}GradARB"), ls("textureGrad"));
        m.insert(format!("shadow{d}ProjGradARB"), ls("textureProjGrad"));
    }
    // GL_EXT_texture_array.
    for d in ["1DArray", "2DArray"] {
        m.insert(format!("texture{d}"), lt("texture"));
        m.insert(format!("texture{d}Lod"), lt("textureLod"));
        m.insert(format!("shadow{d}"), ls("texture"));
    }
    m.insert("shadow1DArrayLod".into(), ls("textureLod"));
    // ESSL 1.00 GL_EXT_shader_texture_lod (any stage) and GL_EXT_shadow_samplers (a float result).
    m.insert("texture2DLodEXT".into(), lt("textureLod"));
    m.insert("texture2DProjLodEXT".into(), lt("textureProjLod"));
    m.insert("textureCubeLodEXT".into(), lt("textureLod"));
    m.insert("texture2DGradEXT".into(), lt("textureGrad"));
    m.insert("texture2DProjGradEXT".into(), lt("textureProjGrad"));
    m.insert("textureCubeGradEXT".into(), lt("textureGrad"));
    m.insert("shadow2DEXT".into(), lt("texture"));
    m.insert("shadow2DProjEXT".into(), lt("textureProj"));
    // GL_EXT_gpu_shader4: Offset / Grad / texel fetch / size variants for every sampler dimension (integer samplers too).
    let mut add = |m: &mut HashMap<String, LegacyTexture>, n: String, modern: &'static str, shadow: bool| {
        if !m.contains_key(&n) {
            m.insert(n.clone(), LegacyTexture { modern, shadow });
            gs4.insert(n);
        }
    };
    let all = ["1D", "2D", "3D", "Cube", "2DRect", "1DArray", "2DArray"];
    let proj_dims = ["1D", "2D", "3D", "2DRect"];
    let lod_dims = ["1D", "2D", "3D", "Cube", "1DArray", "2DArray"];
    for d in all {
        add(&mut m, format!("texture{d}"), "texture", false);
        add(&mut m, format!("texture{d}Grad"), "textureGrad", false);
        if d != "Cube" {
            add(&mut m, format!("texture{d}Offset"), "textureOffset", false);
            add(&mut m, format!("texture{d}GradOffset"), "textureGradOffset", false);
        }
        if proj_dims.contains(&d) {
            add(&mut m, format!("texture{d}Proj"), "textureProj", false);
            add(&mut m, format!("texture{d}ProjOffset"), "textureProjOffset", false);
            add(&mut m, format!("texture{d}ProjGrad"), "textureProjGrad", false);
            add(&mut m, format!("texture{d}ProjGradOffset"), "textureProjGradOffset", false);
        }
        if lod_dims.contains(&d) {
            add(&mut m, format!("texture{d}Lod"), "textureLod", false);
            if d != "Cube" {
                add(&mut m, format!("texture{d}LodOffset"), "textureLodOffset", false);
            }
        }
        if ["1D", "2D", "3D"].contains(&d) {
            add(&mut m, format!("texture{d}ProjLod"), "textureProjLod", false);
            add(&mut m, format!("texture{d}ProjLodOffset"), "textureProjLodOffset", false);
        }
        add(&mut m, format!("texelFetch{}", if d == "Cube" { "Buffer" } else { d }), "texelFetch", false);
        if d != "Cube" {
            add(&mut m, format!("texelFetch{d}Offset"), "texelFetchOffset", false);
        }
        add(&mut m, format!("textureSize{d}"), "textureSize", false);
    }
    add(&mut m, "textureSizeBuffer".into(), "textureSize", false);
    // GL_AMD_texture_texture4: texture4(sampler2D, vec2) gathers the four texels of the bilinear footprint.
    m.insert("texture4".into(), lt("textureGather"));
    for d in ["1D", "2D", "2DRect", "Cube", "1DArray", "2DArray"] {
        add(&mut m, format!("shadow{d}"), "texture", true);
        add(&mut m, format!("shadow{d}Grad"), "textureGrad", true);
        if d != "Cube" {
            add(&mut m, format!("shadow{d}Offset"), "textureOffset", true);
            add(&mut m, format!("shadow{d}GradOffset"), "textureGradOffset", true);
        }
        if ["1D", "2D", "2DRect"].contains(&d) {
            add(&mut m, format!("shadow{d}Proj"), "textureProj", true);
            add(&mut m, format!("shadow{d}ProjOffset"), "textureProjOffset", true);
            add(&mut m, format!("shadow{d}ProjGrad"), "textureProjGrad", true);
            add(&mut m, format!("shadow{d}ProjGradOffset"), "textureProjGradOffset", true);
        }
        if ["1D", "2D", "1DArray"].contains(&d) {
            add(&mut m, format!("shadow{d}Lod"), "textureLod", true);
            add(&mut m, format!("shadow{d}LodOffset"), "textureLodOffset", true);
        }
        if ["1D", "2D"].contains(&d) {
            add(&mut m, format!("shadow{d}ProjLod"), "textureProjLod", true);
            add(&mut m, format!("shadow{d}ProjLodOffset"), "textureProjLodOffset", true);
        }
    }
    Legacy { map: m, gpu_shader4: gs4 }
});

static SPECIAL: LazyLock<HashSet<String>> = LazyLock::new(|| {
    let mut s: HashSet<String> = SPECIAL_BASE.iter().map(|x| x.to_string()).collect();
    for (n, _, _) in SPARSE_LOOKUPS {
        s.insert(n.to_string());
    }
    for n in LEGACY.map.keys() {
        s.insert(n.clone());
    }
    s
});

/// `SPECIAL.has(name)`: functions emitted by `emitSpecial` / `emitTexture` / `emitImage` (atomics, barriers, textures,
/// images, sparse lookups, legacy texture names).
pub fn is_special(name: &str) -> bool {
    SPECIAL.contains(name)
}

/// `GPU_SHADER4_TEXTURES.has(name)`: legacy texture function names that only GL_EXT_gpu_shader4 provides.
pub fn is_gpu_shader4_texture(name: &str) -> bool {
    LEGACY.gpu_shader4.contains(name)
}

pub fn legacy_texture_function(name: &str) -> Option<LegacyTexture> {
    LEGACY.map.get(name).copied()
}

pub fn is_builtin_function(name: &str) -> bool {
    TABLES.sigs.contains_key(name) || is_special(name) || is_subgroup_function(name)
}

/// Result of resolving a generic math builtin overload.
#[derive(Clone, Debug)]
pub struct Match {
    pub sig: Sig,
    pub n: u32,
    /// Scalar kind of each argument after conversion.
    pub arg_types: Vec<GType>,
    pub ret: GType,
}

fn tok_type(tok: &str, n: u32, m: Option<(u32, u32)>) -> Option<GType> {
    let out = tok.strip_prefix('o').unwrap_or(tok);
    Some(match out {
        "F" | "vF" => vec(ScalarKind::Float, n),
        "I" | "vI" => vec(ScalarKind::Int, n),
        "U" | "vU" => vec(ScalarKind::Uint, n),
        "B" | "vB" => vec(ScalarKind::Bool, n),
        "D" | "vD" => vec(ScalarKind::Double, n),
        "X" | "vX" => vec(ScalarKind::Int64, n),
        "Y" | "vY" => vec(ScalarKind::Uint64, n),
        "x" => INT64,
        "y" => UINT64,
        "i2" => vec(ScalarKind::Int, 2),
        "h2" => vec(ScalarKind::Float16, 2),
        "d" => DOUBLE,
        "u2" => vec(ScalarKind::Uint, 2),
        "dv3" => vec(ScalarKind::Double, 3),
        "f" => FLOAT,
        "i" => INT,
        "u" => UINT,
        "b" => BOOL,
        "v2" => vec(ScalarKind::Float, 2),
        "v3" => vec(ScalarKind::Float, 3),
        "v4" => vec(ScalarKind::Float, 4),
        "void" => VOID,
        "M" | "Q" => return m.map(|(c, r)| mat(c, r, false, false)),
        "DM" | "DQ" => return m.map(|(c, r)| mat(c, r, true, false)),
        _ => return None,
    })
}

fn match_sig(s: &Sig, args: &[EV]) -> Option<(Match, f64)> {
    if s.args.len() != args.len() {
        return None;
    }
    // Determine N from the first generic argument.
    let mut n: u32 = 0;
    let mut mshape: Option<(u32, u32)> = None;
    for (i, a) in args.iter().enumerate() {
        let tok = s.args[i].strip_prefix('o').unwrap_or(&s.args[i]);
        let t = &a.ty;
        if ["F", "I", "U", "B", "D", "X", "Y", "vF", "vI", "vU", "vB", "vD", "vX", "vY"].contains(&tok) {
            let sz = match t {
                GType::Vector(_, n) => *n,
                GType::Scalar(_) => 1,
                _ => 0,
            };
            if sz == 0 {
                return None;
            }
            if tok.starts_with('v') && sz < 2 {
                return None;
            }
            if n == 0 {
                n = sz;
            } else if n != sz {
                return None;
            }
        }
        if ["M", "Q", "DM", "DQ"].contains(&tok) {
            let GType::Matrix(mm) = t else { return None };
            if (tok == "Q" || tok == "DQ") && mm.c != mm.r {
                return None;
            }
            match mshape {
                None => mshape = Some((mm.c, mm.r)),
                Some((c, r)) => {
                    if c != mm.c || r != mm.r {
                        return None;
                    }
                }
            }
        }
    }
    if n == 0 {
        n = 1;
    }
    let mut cost = 0.0;
    let mut arg_types = Vec::new();
    for (i, a) in args.iter().enumerate() {
        let tok = s.args[i].as_str();
        // 'wF': a float vector whose size is independent of N (outerProduct's second argument).
        let want = if tok == "wF" || tok == "wD" {
            match &a.ty {
                GType::Vector(_, wn) => Some(vec(if tok == "wD" { ScalarKind::Double } else { ScalarKind::Float }, *wn)),
                _ => None,
            }
        } else {
            tok_type(tok, n, mshape)
        };
        let want = want?;
        let is_out = tok.starts_with('o');
        if is_out {
            if !type_equals(&want, &a.ty) {
                return None;
            }
        } else {
            let c = conversion_cost(&a.ty, &want);
            if c == f64::INFINITY {
                return None;
            }
            cost += c;
        }
        arg_types.push(want);
    }
    let ret = if (s.ret == "M" || s.ret == "DM") && (s.args[0] == "vF" || s.args[0] == "vD") {
        let second = if let GType::Vector(_, vn) = &args[1].ty { *vn } else { 1 };
        mat(second, n, s.ret == "DM", false)
    } else if (s.ret == "M" || s.ret == "DM") && mshape.is_some() {
        let (c, r) = mshape.unwrap();
        mat(c, r, s.ret == "DM", false)
    } else {
        tok_type(&s.ret, n, mshape)?
    };
    Some((Match { sig: s.clone(), n, arg_types, ret }, cost))
}

/// The best overload of generic math builtin `name` for `args` (lowest implicit-conversion cost), or None.
pub fn resolve(name: &str, args: &[EV]) -> Option<Match> {
    let mut best: Option<Match> = None;
    let mut best_cost = f64::INFINITY;
    for s in sigs_of(name).unwrap_or(&[]) {
        if let Some((m, cost)) = match_sig(s, args) {
            if cost < best_cost {
                best = Some(m);
                best_cost = cost;
            }
        }
    }
    best
}

/// GLSL name -> WGSL builtin name where they differ (`RENAMED`).
pub static RENAMED: &[(&str, &str)] = &[
    ("inversesqrt", "inverseSqrt"), ("roundEven", "round"), ("faceforward", "faceForward"),
    ("dFdx", "dpdx"), ("dFdy", "dpdy"), ("dFdxFine", "dpdxFine"), ("dFdyFine", "dpdyFine"), ("dFdxCoarse", "dpdxCoarse"),
    ("dFdyCoarse", "dpdyCoarse"), ("fwidth", "fwidth"), ("fwidthFine", "fwidthFine"), ("fwidthCoarse", "fwidthCoarse"),
    ("packUnorm2x16", "pack2x16unorm"), ("packSnorm2x16", "pack2x16snorm"), ("packHalf2x16", "pack2x16float"),
    ("packUnorm4x8", "pack4x8unorm"), ("packSnorm4x8", "pack4x8snorm"), ("unpackUnorm2x16", "unpack2x16unorm"),
    ("unpackSnorm2x16", "unpack2x16snorm"), ("unpackHalf2x16", "unpack2x16float"), ("unpackUnorm4x8", "unpack4x8unorm"),
    ("unpackSnorm4x8", "unpack4x8snorm"), ("bitfieldReverse", "reverseBits"),
];

/// `RENAMED[name]`.
pub fn renamed(name: &str) -> Option<&'static str> {
    RENAMED.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
}
