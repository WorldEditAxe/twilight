//! Identifier hygiene (port of `src/glsl/names.ts`): GLSL identifiers that are WGSL keywords, reserved words or
//! predeclared names get renamed. Generated identifiers all start with `_w`.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

const WGSL_WORDS: &str = "\
alias break case const const_assert continue continuing default diagnostic discard else enable false fn for if let
loop override requires return struct switch true var while
NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become binding_array cast
catch class co_await co_return co_yield coherent column_major common compile compile_fragment concept const_cast
consteval constexpr constinit crate debugger decltype delete demote demote_to_helper do dynamic_cast enum explicit
export extends extern external fallthrough filter final finally friend from fxgroup get goto groupshared highp impl
implements import inline instanceof interface layout lowp macro macro_rules match mediump meta mod module move mut
mutable namespace new nil noexcept noinline nointerpolation noperspective null nullptr of operator package
packoffset partition pass patch pixelfragment precise precision premerge priv protected pub public readonly ref
regardless register reinterpret_cast require resource restrict self set shared sizeof smooth snorm static
static_assert static_cast std subroutine super target template this thread_local throw trait try type typedef
typeid typename typeof union unless unorm unsafe unsized use using varying virtual volatile wgsl where with
writeonly yield
array atomic bool f16 f32 i32 u32 mat2x2 mat2x3 mat2x4 mat3x2 mat3x3 mat3x4 mat4x2 mat4x3 mat4x4 ptr sampler
sampler_comparison texture_1d texture_2d texture_2d_array texture_3d texture_cube texture_cube_array
texture_multisampled_2d texture_depth_multisampled_2d texture_external texture_storage_1d texture_storage_2d
texture_storage_2d_array texture_storage_3d texture_depth_2d texture_depth_2d_array texture_depth_cube
texture_depth_cube_array vec2 vec3 vec4 vec2i vec3i vec4i vec2u vec3u vec4u vec2f vec3f vec4f vec2h vec3h vec4h
mat2x2f mat2x3f mat2x4f mat3x2f mat3x3f mat3x4f mat4x2f mat4x3f mat4x4f read write read_write function private
workgroup uniform storage handle bgra8unorm rgba8unorm rgba8snorm rgba8uint rgba8sint rgba16uint rgba16sint
rgba16float r32uint r32sint r32float rg32uint rg32sint rg32float rgba32uint rgba32sint rgba32float
bitcast all any select arrayLength abs acos acosh asin asinh atan atanh atan2 ceil clamp cos cosh countLeadingZeros
countOneBits countTrailingZeros cross degrees determinant distance dot dot4U8Packed dot4I8Packed exp exp2
extractBits faceForward firstLeadingBit firstTrailingBit floor fma fract frexp insertBits inverseSqrt ldexp
length log log2 max min mix modf normalize pow quantizeToF16 radians reflect refract reverseBits round saturate
sign sin sinh smoothstep sqrt step tan tanh transpose trunc dpdx dpdxCoarse dpdxFine dpdy dpdyCoarse dpdyFine
fwidth fwidthCoarse fwidthFine textureDimensions textureGather textureGatherCompare textureLoad textureNumLayers
textureNumLevels textureNumSamples textureSample textureSampleBias textureSampleCompare
textureSampleCompareLevel textureSampleGrad textureSampleLevel textureSampleBaseClampToEdge textureStore
atomicLoad atomicStore atomicAdd atomicSub atomicMax atomicMin atomicAnd atomicOr atomicXor atomicExchange
atomicCompareExchangeWeak pack4x8snorm pack4x8unorm pack2x16snorm pack2x16unorm pack2x16float unpack4x8snorm
unpack4x8unorm unpack2x16snorm unpack2x16unorm unpack2x16float storageBarrier workgroupBarrier
workgroupUniformLoad textureBarrier main
";

/// Local names of the generated emulation entry points (tessellation, geometry, vertex pulling, ...): those
/// functions copy user globals around their own locals, so user globals must not be shadowed by them.
const EMULATION_LOCALS: &str = "\
a b c d e f g h i j k l m n o p q r s t u v w x y z ii vi lv ov iv inst rec pid tc gid nwg cnt seq prim
  verts idx id base sum tmp off ok val word w1 w2 x0 y0 z0 r0 r1 r2 p00 p01 p10 p11 uv lod mip face layer cell vp pv sz ws
";

static RESERVED: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| WGSL_WORDS.split_whitespace().chain(EMULATION_LOCALS.split_whitespace()).collect());
static WGSL_RESERVED: LazyLock<HashSet<&'static str>> = LazyLock::new(|| WGSL_WORDS.split_whitespace().collect());

/// `name.replace(/__+/g, '_')`.
fn collapse_dunder(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut run = 0;
    for c in name.chars() {
        if c == '_' {
            run += 1;
            continue;
        }
        if run > 0 {
            out.push('_');
            run = 0;
        }
        out.push(c);
    }
    if run > 0 {
        out.push('_');
    }
    out
}

/// WGSL name of a structure field: deterministic (the linker and the translator compute it independently)
/// and only renamed when the GLSL name is not a valid WGSL member name.
pub fn wgsl_field_name(name: &str) -> String {
    if WGSL_RESERVED.contains(name) || name.starts_with("_w") || name.starts_with("__") || name == "_" || name.contains("__") {
        let c = collapse_dunder(name);
        return format!("f_{}", c.strip_prefix('_').unwrap_or(&c));
    }
    name.to_string()
}

/// Renames GLSL identifiers into valid, non-colliding WGSL identifiers.
pub struct NameMapper {
    map: HashMap<String, String>,
    used: HashSet<String>,
    counter: u64,
}

impl NameMapper {
    pub fn new<I: IntoIterator<Item = String>>(all_identifiers: I) -> NameMapper {
        NameMapper { map: HashMap::new(), used: all_identifiers.into_iter().collect(), counter: 0 }
    }

    /// Map a user identifier. Stable: the same GLSL name always maps to the same WGSL name.
    pub fn ident(&mut self, name: &str) -> String {
        if let Some(r) = self.map.get(name) {
            return r.clone();
        }
        let mut r = name.to_string();
        if RESERVED.contains(name) || name.starts_with("_w") || name.starts_with("__") || name == "_" {
            let base = if name.starts_with('_') { format!("u{name}") } else { name.to_string() };
            let base = collapse_dunder(&base);
            r = format!("{base}_");
            while self.used.contains(&r) || RESERVED.contains(r.as_str()) {
                r.push('_');
            }
        } else if name.contains("__") {
            r = format!("{}_dunder", collapse_dunder(name));
            while self.used.contains(&r) {
                r.push('_');
            }
        }
        self.used.insert(r.clone());
        self.map.insert(name.to_string(), r.clone());
        r
    }

    /// A fresh identifier distinct from every user identifier (TS default hint `'t'`: use `fresh("t")`).
    pub fn fresh(&mut self, hint: &str) -> String {
        loop {
            let n = format!("_w{hint}{}", self.counter);
            self.counter += 1;
            if !self.used.contains(&n) {
                self.used.insert(n.clone());
                return n;
            }
        }
    }
}

pub fn is_wgsl_reserved(name: &str) -> bool {
    RESERVED.contains(name)
}
