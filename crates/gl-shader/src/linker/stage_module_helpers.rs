//! Stage modules: binding helpers (non-seamless cube maps, border texels, multisample samplers), the clip-area
//! function, half-float emulation and the fp64 call hoisting. Ports the helper functions of
//! `src/glsl/linker/stage-module.ts`.
use std::sync::LazyLock;

use indexmap::{IndexMap, IndexSet};
use regex::Regex;

use crate::types::{SamplerDim, SamplerType, SampledKind};

/// Non-seamless cube map access of a float cube sampler (see nsCubeHelpers): `_wns_<tex>` selects the manual
/// path in the translated code; the non-seamless variant binds the faces as a 2D array (`<tex>_nsf`).
/// (`faces` without `on`: seamless filtering, but lookups the hardware cannot do read the faces: see emitTexture.)
/// `bt`: the variant binds the stored border texels of the cube map (`<tex>_bt`, declared by the caller; compatibility faces
/// with a border): the faces are filtered with them (`ns_cube_border_helpers`).
#[allow(clippy::too_many_arguments)]
pub fn cube_face_binding(tex_var: &str, shadow: bool, g: i64, binding: i64, on: bool, faces: bool, seamless: bool, bt: bool) -> Vec<String> {
    let k = if shadow { 'd' } else { 'f' };
    let r = if shadow { "f32" } else { "vec4<f32>" };
    let sig = format!("(d: vec3<f32>, ly: i32, lambda: f32, rf: f32, st: _WSmpState) -> {r}");
    let gsig = "(d: vec3<f32>, ly: i32, c: i32, rf: f32, st: _WSmpState) -> vec4<f32>";
    if !on && !faces {
        return vec![
            format!("const _wns_{tex_var} = false;"),
            format!("fn _wnsc_{tex_var}{sig} {{ return {r}(0.0f); }}"),
            format!("fn _wnsg_{tex_var}{gsig} {{ return vec4<f32>(0.0f); }}"),
        ];
    }
    vec![
        format!("@group({g}) @binding({binding}) var {tex_var}_nsf: {};", if shadow { "texture_depth_2d_array" } else { "texture_2d_array<f32>" }),
        format!("const _wns_{tex_var} = {on};"),
        // (A format the device cannot filter, filtered by hand across the edges of the faces.)
        if bt && on && !seamless {
            format!("fn _wnsc_{tex_var}{sig} {{ return _w_nscb_{k}({tex_var}_nsf, {tex_var}_bt, d, ly, lambda, rf, st); }}")
        } else if seamless && !shadow {
            format!("fn _wnsc_{tex_var}{sig} {{ return _w_cubered({tex_var}_nsf, d, ly, lambda, st); }}")
        } else {
            format!("fn _wnsc_{tex_var}{sig} {{ return _w_nsc_{k}({tex_var}_nsf, d, ly, lambda, rf, st); }}")
        },
        if bt && on && !seamless {
            format!("fn _wnsg_{tex_var}{gsig} {{ return _w_nsgb_{k}({tex_var}_nsf, {tex_var}_bt, d, ly, c, rf, st); }}")
        } else {
            format!("fn _wnsg_{tex_var}{gsig} {{ return _w_nsg_{k}({tex_var}_nsf, d, ly, c, rf, st); }}")
        },
    ]
}

/// Border texel access of a float 1D / 2D sampler (see borderTexelHelpers): `_wbt_<tex>` selects the manual
/// path in the translated code; the variant binds the border store (`<tex>_bt`, one layer per level holding the
/// level's image with its border, interior unused).
///
/// `gather`: the code gathers from the sampler by the border store too (`_wbtg_<tex>`, 2D / 2D array samplers: see
/// `border_gather_helper`).
pub fn border_texel_binding(tex_var: &str, t: &SamplerType, g: i64, binding: i64, on: bool, gather: bool) -> Vec<String> {
    let gsig = "(uv: vec2<f32>, ly: i32, lv: i32, off: vec2<i32>, c: i32, rf: f32, st: _WSmpState) -> vec4<f32>";
    let gather_fn = |on: bool| -> Vec<String> {
        if !gather || t.dim != SamplerDim::D2 {
            return Vec::new();
        }
        if !on {
            return vec![format!("fn _wbtg_{tex_var}{gsig} {{ return vec4<f32>(0.0f); }}")];
        }
        let h = format!("_w_btg_{}_{}", if t.arrayed { "2da" } else { "2d" }, if t.shadow { "d" } else { "f" });
        vec![format!("fn _wbtg_{tex_var}{gsig} {{ return {h}({tex_var}, {tex_var}_bt, uv, ly, lv, off, c, rf, st); }}")]
    };
    let mut lines = border_texel_binding_lines(tex_var, t, g, binding, on);
    lines.extend(gather_fn(on));
    lines
}

fn border_texel_binding_lines(tex_var: &str, t: &SamplerType, g: i64, binding: i64, on: bool) -> Vec<String> {
    if t.shadow {
        // Depth comparisons by hand of 1D / 2D (array) shadow samplers (`manual_sample`): `_wbtd_<tex>` compares the stored
        // border texels (R32Float store, see border_texel_depth_helpers) in this variant, and is the comparison by hand
        // without them (manual_sample_helper's `_w_msmp_<2d|2da>_f`) in the others.
        let sig = "(bt: bool, uv: vec2<f32>, ly: i32, lambda: f32, off: vec2<i32>, rf: f32, st: _WSmpState) -> f32";
        if !on {
            let msmp = if t.arrayed { "_w_msmp_2da_f" } else { "_w_msmp_2d_f" };
            return vec![
                format!("const _wbt_{tex_var} = false;"),
                format!("fn _wbtd_{tex_var}{sig} {{ return {msmp}({tex_var}, uv, ly, lambda, off, rf, st); }}"),
            ];
        }
        let dims = if t.dim == SamplerDim::D1 { 1 } else { 2 };
        let a = if t.arrayed { "a" } else { "" };
        return vec![
            format!("@group({g}) @binding({binding}) var {tex_var}_bt: texture_2d_array<f32>;"),
            format!("const _wbt_{tex_var} = true;"),
            format!("fn _wbtd_{tex_var}{sig} {{ return _w_btd{dims}{a}({tex_var}, {tex_var}_bt, uv, ly, lambda, off, rf, st); }}"),
        ];
    }
    if t.arrayed || t.dim == SamplerDim::D3 || t.dim == SamplerDim::Cube {
        // borderTexelHelpersExt: arrays, 3D textures, cube maps (interior read from the faces' 2D array view <tex>_nsf).
        let kind = if t.dim == SamplerDim::Cube { "c" } else if t.dim == SamplerDim::D3 { "3" } else if t.dim == SamplerDim::D1 { "a1" } else { "a2" };
        let sig = "(c: vec4<f32>, lambda: f32, off: vec3<i32>, st: _WSmpState) -> vec4<f32>";
        if !on {
            return vec![format!("const _wbt_{tex_var} = false;"), format!("fn _wbtx_{tex_var}{sig} {{ return vec4<f32>(0.0f); }}")];
        }
        let tv = if t.dim == SamplerDim::Cube { format!("{tex_var}_nsf") } else { tex_var.to_string() };
        return vec![
            format!("@group({g}) @binding({binding}) var {tex_var}_bt: texture_2d_array<f32>;"),
            format!("const _wbt_{tex_var} = true;"),
            format!("fn _wbtx_{tex_var}{sig} {{ return _w_btx_{kind}({tv}, {tex_var}_bt, c, lambda, off, st); }}"),
        ];
    }
    let dims = if t.dim == SamplerDim::D1 { 1 } else { 2 };
    let sig = "(uv: vec2<f32>, lambda: f32, off: vec2<i32>, st: _WSmpState) -> vec4<f32>";
    if !on {
        return vec![format!("const _wbt_{tex_var} = false;"), format!("fn _wbts_{tex_var}{sig} {{ return vec4<f32>(0.0f); }}")];
    }
    vec![
        format!("@group({g}) @binding({binding}) var {tex_var}_bt: texture_2d_array<f32>;"),
        format!("const _wbt_{tex_var} = true;"),
        format!("fn _wbts_{tex_var}{sig} {{ return _w_bts{dims}({tex_var}, {tex_var}_bt, uv, lambda, off, st); }}"),
    ]
}

/// Area of the pixel square (offsets [-0.5, 0.5] from the center) inside the half-planes
/// dot(p.xy, offset) + p.z >= 0 (the first n of them): the square clipped polygon by polygon, shoelace area.
pub const CLIP_AREA_WGSL: &str = "fn _w_clip_area(pl: array<vec3<f32>, 4>, n: u32) -> f32 {
  var a = array<vec2<f32>, 8>(vec2<f32>(-0.5f, -0.5f), vec2<f32>(0.5f, -0.5f), vec2<f32>(0.5f, 0.5f), vec2<f32>(-0.5f, 0.5f),
    vec2<f32>(0.0f), vec2<f32>(0.0f), vec2<f32>(0.0f), vec2<f32>(0.0f));
  var cnt = 4u;
  for (var i = 0u; i < n; i++) {
    let p = pl[i];
    var b: array<vec2<f32>, 8>;
    var m = 0u;
    for (var j = 0u; j < cnt; j++) {
      let s = a[j];
      let e = a[(j + 1u) % cnt];
      let ds = dot(p.xy, s) + p.z;
      let de = dot(p.xy, e) + p.z;
      if (ds >= 0.0f && m < 8u) { b[m] = s; m++; }
      if ((ds >= 0.0f) != (de >= 0.0f) && m < 8u) { b[m] = s + (e - s) * (ds / (ds - de)); m++; }
    }
    a = b;
    cnt = m;
    if (cnt < 3u) { return 0.0f; }
  }
  var area = 0.0f;
  for (var j = 0u; j < cnt; j++) {
    let s = a[j];
    let e = a[(j + 1u) % cnt];
    area += s.x * e.y - e.x * s.y;
  }
  return clamp(abs(area) * 0.5f, 0.0f, 1.0f);
}";

/// Multisample sampler binding and its access helpers (_wms_load / _wms_size / _wms_samples, called by the
/// translated texelFetch / textureSize / textureSamples). Natively multisampled 2D textures bind as
/// texture_multisampled_2d; emulated ones, and every sampler2DMSArray (WebGPU has no multisampled arrays),
/// bind as a texture_2d_array with one layer per sample (GL layer L, sample s at L * samples + s), the sample
/// count coming from the sampler state record (p.w).
pub fn ms_sampler_binding(tex_var: &str, s: SampledKind, g: i64, binding: i64, layered: bool, state_idx: usize, sign_flip: bool) -> Vec<String> {
    let t = match s {
        SampledKind::Int => "i32",
        SampledKind::Uint => "u32",
        SampledKind::Float => "f32",
    };
    // Integer texture of the other signedness bound (isampler2DMS on an unsigned texture...): the texel bits.
    let tt = if sign_flip {
        if t == "i32" { "u32" } else { "i32" }
    } else {
        t
    };
    let cast = |e: String| if sign_flip { format!("bitcast<vec4<{t}>>({e})") } else { e };
    if !layered {
        return vec![
            format!("@group({g}) @binding({binding}) var {tex_var}: texture_multisampled_2d<{tt}>;"),
            format!("fn _wms_load_{tex_var}(p: vec2<i32>, layer: i32, s: i32) -> vec4<{t}> {{ return {}; }}", cast(format!("textureLoad({tex_var}, p, s)"))),
            format!("fn _wms_size_{tex_var}() -> vec3<i32> {{ return vec3<i32>(vec2<i32>(textureDimensions({tex_var})), 1i); }}"),
            format!("fn _wms_samples_{tex_var}() -> i32 {{ return i32(textureNumSamples({tex_var})); }}"),
        ];
    }
    let n = format!("max(_u._w_smp[{state_idx}u].p.w, 1i)");
    // Arrays of more sample slots than array layers (GLTexture.msWrap; border = (GL layers, block width)): slot g at
    // layer g % layers in the block of columns g / layers.
    let wb = format!("i32(_u._w_smp[{state_idx}u].border.y)");
    vec![
        format!("@group({g}) @binding({binding}) var {tex_var}: texture_2d_array<{tt}>;"),
        format!("fn _wms_load_{tex_var}(p: vec2<i32>, layer: i32, s: i32) -> vec4<{t}> {{ let n = {n}; var g = layer * n + clamp(s, 0i, n - 1i); var q = p; let bw = {wb};")
            + &format!(
                " if (bw > 0i) {{ let m = max(i32(textureNumLayers({tex_var})), 1i); q.x += bw * (g / m); g = g % m; }} return {}; }}",
                cast(format!("textureLoad({tex_var}, q, g, 0i)"))
            ),
        format!("fn _wms_size_{tex_var}() -> vec3<i32> {{ let bw = {wb}; if (bw > 0i) {{ return vec3<i32>(bw, i32(textureDimensions({tex_var}, 0i).y), i32(_u._w_smp[{state_idx}u].border.x)); }}")
            + &format!(" return vec3<i32>(vec2<i32>(textureDimensions({tex_var}, 0i)), i32(textureNumLayers({tex_var})) / {n}); }}"),
        format!("fn _wms_samples_{tex_var}() -> i32 {{ return {n}; }}"),
    ]
}

static RE_F16: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bf16\b").unwrap());
static RE_H_LITERAL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(^|[^\w.])(\d[\d.]*(?:e[+-]?\d+)?)h\b").unwrap());

/// Half floats emulated in f32 (devices without 'shader-f16', GL_AMD_gpu_shader_half_float): the translator rounds
/// the results of half operations to binary16 (_w_hr); the module spells f16 types and literals as f32.
pub fn emulate_half(code: &str) -> String {
    let a = RE_F16.replace_all(code, "f32");
    RE_H_LITERAL.replace_all(&a, "${1}${2}f").into_owned()
}

/// Identifiers of WGSL types / constructors and literals that may appear in a pure expression (`PURE_WORDS`).
pub fn pure_word(id: &str) -> bool {
    static RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(?:vec[234]|mat[234]x[234]|array|u32|i32|f32|bool|true|false)$").unwrap());
    RE.is_match(id)
}

static RE_PRIVATE_DECL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?m)^(?:var<private>|const)\s+(\w+)").unwrap());
static RE_FIELD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.\w+").unwrap());
static RE_NUMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b\d[\w.]*").unwrap());
static RE_IDENT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b[A-Za-z_]\w*\b").unwrap());
static RE_D_CALL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b_d_\w+\(").unwrap());
static RE_PURE_FN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^_(?:d|u64)_\w+$").unwrap());

/// Common subexpression elimination for software double-precision calls (`_d_*`, see fp64.ts) in the shader's
/// main function: a call repeated with the same operands that only read stage inputs, the default uniform block
/// and constants (none of which main can change) is evaluated once, at the start of main. Shader compilers
/// inline every call of these large functions: a geometry shader emitting four vertices, each from the same
/// double inputs, otherwise compiles four copies of every operation (KHR-GL46 gpu_shader_fp64 fp64.varyings:
/// 17 s instead of 2 s per geometry shader on NVIDIA).
pub fn hoist_fp64_calls(body: &str, all: &str) -> String {
    let Some(start) = body.find("fn _wmain() {") else { return body.to_string() };
    if !body.contains("_d_") {
        return body.to_string();
    }
    // Its closing brace: the first at the start of a line (main may be the last function).
    let end = match body[start..].find("\n}\n") {
        Some(i) => start + i,
        None if body.ends_with("\n}") => body.len() - 2,
        None => return body.to_string(),
    };
    let mut main = body[start..end].to_string();
    // Immutable names: module-scope private variables no function of the stage writes (stage inputs, written by
    // the entry point only), constants, and the default uniform block.
    let mut immutable: IndexSet<String> = IndexSet::new();
    immutable.insert("_u".to_string());
    for m in RE_PRIVATE_DECL.captures_iter(all) {
        immutable.insert(m[1].to_string());
    }
    let names: Vec<String> = immutable.iter().cloned().collect();
    for name in names {
        if name == "_u" {
            continue;
        }
        let esc = regex::escape(&name);
        // Assignment / compound assignment statement, increment, or pointer to it.
        let (Some(assign), Some(other)) = (
            build_regex(&format!(r"(?m)(?:^|[;{{}}])\s*{esc}\b[^;{{}}=]*?(?:[-+*/%&|^]|<<|>>)?=(?:[^=]|\z)")),
            build_regex(&format!(r"\b{esc}\b[^;]*?(?:\+\+|--)|&\s*{esc}\b")),
        ) else {
            continue;
        };
        if assign.is_match(body) || other.is_match(body) {
            immutable.shift_remove(&name);
        }
    }
    let pure = |call: &str| -> bool {
        let a = RE_FIELD.replace_all(call, "");
        let b = RE_NUMBER.replace_all(&a, "");
        RE_IDENT.find_iter(&b).all(|m| {
            let id = m.as_str();
            immutable.contains(id) || pure_word(id) || RE_PURE_FN.is_match(id)
        })
    };
    // Maximal pure `_d_*(...)` calls, by text.
    let mut counts: IndexMap<String, usize> = IndexMap::new();
    let bytes = main.as_bytes();
    let mut pos = 0;
    while let Some(m) = RE_D_CALL.find_at(&main, pos) {
        let mut k = m.end();
        let mut depth = 1;
        while depth > 0 && k < bytes.len() {
            if bytes[k] == b'(' {
                depth += 1;
            } else if bytes[k] == b')' {
                depth -= 1;
            }
            k += 1;
        }
        let call = &main[m.start()..k];
        if !pure(call) {
            pos = m.end();
            continue;
        }
        *counts.entry(call.to_string()).or_insert(0) += 1;
        pos = k;
    }
    let mut lets: Vec<String> = Vec::new();
    let mut sorted: Vec<(String, usize)> = counts.into_iter().collect();
    sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    for (call, n) in sorted {
        if n < 2 {
            continue;
        }
        let parts: Vec<&str> = main.split(call.as_str()).collect();
        if parts.len() < 3 {
            continue;
        }
        let v = format!("_wcse{}", lets.len());
        main = parts.join(&v);
        lets.push(format!("  let {v} = {call};"));
    }
    if lets.is_empty() {
        return body.to_string();
    }
    main = main.replacen("fn _wmain() {", &format!("fn _wmain() {{\n{}", lets.join("\n")), 1);
    format!("{}{}{}", &body[..start], main, &body[end..])
}

/// A regex built from user-derived names: `None` when it exceeds the (generous) size limit, instead of a panic.
pub(crate) fn build_regex(pattern: &str) -> Option<Regex> {
    regex::RegexBuilder::new(pattern).size_limit(1 << 28).build().ok()
}

/// What the whole-word search of an ASCII word `name` in `text` found.
enum Words {
    /// Start offsets of the whole-word occurrences.
    Found(Vec<usize>),
    /// An occurrence has a non-ASCII neighbour, so only the (Unicode-aware) `\b` of the regex can tell.
    Undecided,
}

/// `\bname\b` for a `name` of ASCII word characters (`None` for any other name): an occurrence counts when no word
/// character is next to it. `stop_at_first` ends the search at the first whole-word occurrence.
fn whole_words(text: &str, name: &str, stop_at_first: bool) -> Option<Words> {
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    let b = text.as_bytes();
    let word = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut hits = Vec::new();
    let mut undecided = false;
    for (i, _) in text.match_indices(name) {
        let before = i.checked_sub(1).map(|p| b[p]);
        let after = b.get(i + name.len()).copied();
        if before.is_some_and(|c| c >= 0x80) || after.is_some_and(|c| c >= 0x80) {
            undecided = true;
        } else if !before.is_some_and(word) && !after.is_some_and(word) {
            hits.push(i);
            if stop_at_first {
                break;
            }
        }
    }
    // (A hit is a hit; the occurrences without one are only in doubt when no occurrence is a hit, or when all are wanted.)
    if undecided && (!stop_at_first || hits.is_empty()) {
        return Some(Words::Undecided);
    }
    Some(Words::Found(hits))
}

/// `body.replace(new RegExp('\\bname\\b', 'g'), to)`.
pub fn replace_word(text: &str, name: &str, to: &str) -> String {
    if let Some(Words::Found(hits)) = whole_words(text, name, false) {
        let mut out = String::with_capacity(text.len());
        let mut at = 0;
        for i in hits {
            out.push_str(&text[at..i]);
            out.push_str(to);
            at = i + name.len();
        }
        out.push_str(&text[at..]);
        return out;
    }
    match build_regex(&format!(r"\b{}\b", regex::escape(name))) {
        Some(re) => re.replace_all(text, regex::NoExpand(to)).into_owned(),
        None => text.to_string(),
    }
}

/// `new RegExp('\\bname\\b').test(text)`.
pub fn has_word(text: &str, name: &str) -> bool {
    if let Some(Words::Found(hits)) = whole_words(text, name, true) {
        return !hits.is_empty();
    }
    match build_regex(&format!(r"\b{}\b", regex::escape(name))) {
        Some(re) => re.is_match(text),
        None => text.contains(name),
    }
}

/// A storage block that is one runtime array of 32-bit scalars or vectors (`member: array<vecN<f32|u32|i32>>`).
#[derive(Clone, Debug, PartialEq)]
pub struct RawArrayBlock {
    pub member: String,
    pub scalar: &'static str,
    /// Components of an element (1: a scalar).
    pub width: usize,
}

impl RawArrayBlock {
    fn ty(&self, n: usize) -> String {
        if n == 1 { self.scalar.to_string() } else { format!("vec{n}<{}>", self.scalar) }
    }
}

/// The body of a storage block struct (the text between its braces) when it is a [`RawArrayBlock`].
pub fn raw_array_block(struct_body: &str) -> Option<RawArrayBlock> {
    static RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^\s*(?:@align\(\d+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*:\s*array<(?:vec([234])<)?(f32|u32|i32)>?>\s*,?\s*$").unwrap()
    });
    let c = RE.captures(struct_body.trim())?;
    let scalar = match &c[3] {
        "f32" => "f32",
        "u32" => "u32",
        _ => "i32",
    };
    let width = c.get(2).map_or(1, |w| w.as_str().parse().unwrap_or(1));
    Some(RawArrayBlock { member: c[1].to_string(), scalar, width })
}

fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// The index of the bracket closing the one at `open` (`[` or `(`), counting both kinds.
fn closing(s: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0i32;
    for (i, &b) in s.iter().enumerate().skip(open) {
        match b {
            b'[' | b'(' => depth += 1,
            b']' | b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Rewrites the accesses of `body` to storage block variable `var` (a [`RawArrayBlock`] `a`) as accesses to `carrier`
/// (block `c`, same element width) that bitcast the elements: `var.m[i]` reads `bitcast<T>(carrier.cm[i])` and
/// `var.m[i].x = e;` writes `carrier.cm[i].x = bitcast<U>(e);`. Two blocks of different types over one buffer range
/// then share one binding (WebGPU rejects aliasing writable storage bindings, GL allows them). `None` when an access
/// is of another form (pointers, compound assignments, the whole array).
pub fn bitcast_alias_rewrite(body: &str, var: &str, a: &RawArrayBlock, carrier: &str, c: &RawArrayBlock) -> Option<String> {
    if a.width != c.width {
        return None;
    }
    let s = body.as_bytes();
    let mut out = String::with_capacity(body.len());
    let mut at = 0;
    let mut i = 0;
    while let Some(p) = body[i..].find(var).map(|p| p + i) {
        let end = p + var.len();
        if (p > 0 && is_ident(s[p - 1])) || (end < s.len() && is_ident(s[end])) {
            i = end;
            continue;
        }
        let access = format!(".{}", a.member);
        let m_end = end + access.len();
        if !body[end..].starts_with(&access) || (m_end < s.len() && is_ident(s[m_end])) {
            return None;
        }
        let before = body[..p].trim_end();
        if before.ends_with('&') {
            // arrayLength(&var.m): the same stride, the same length.
            if !before[..before.len() - 1].trim_end().ends_with("arrayLength(") {
                return None;
            }
            out.push_str(&body[at..p]);
            out.push_str(&format!("{carrier}.{}", c.member));
            at = m_end;
            i = m_end;
            continue;
        }
        if s.get(m_end) != Some(&b'[') {
            return None;
        }
        let close = closing(s, m_end)?;
        let index = bitcast_alias_rewrite(&body[m_end + 1..close], var, a, carrier, c)?;
        // An optional component: a swizzle or an index.
        let mut k = close + 1;
        let mut n = a.width;
        let mut suffix = String::new();
        if a.width > 1 && s.get(k) == Some(&b'.') {
            let len = s[k + 1..].iter().take_while(|b| b"xyzwrgba".contains(b)).count();
            if len == 0 || (k + 1 + len < s.len() && is_ident(s[k + 1 + len])) {
                return None;
            }
            suffix = body[k..k + 1 + len].to_string();
            n = len;
            k += 1 + len;
        } else if a.width > 1 && s.get(k) == Some(&b'[') {
            let cl = closing(s, k)?;
            suffix = format!("[{}]", bitcast_alias_rewrite(&body[k + 1..cl], var, a, carrier, c)?);
            n = 1;
            k = cl + 1;
        }
        let rest = body[k..].trim_start();
        let op = k + (body[k..].len() - rest.len());
        let target = format!("{carrier}.{}[{index}]{suffix}", c.member);
        out.push_str(&body[at..p]);
        if rest.starts_with('=') && !rest.starts_with("==") {
            let semi = op + 1 + body[op + 1..].find(';')?;
            // (A `;` inside brackets would end the statement early: none in an expression.)
            let value = bitcast_alias_rewrite(&body[op + 1..semi], var, a, carrier, c)?;
            out.push_str(&format!("{target} = bitcast<{}>({})", c.ty(n), value.trim()));
            at = semi;
            i = semi;
        } else if ["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "++", "--"].iter().any(|o| rest.starts_with(o)) {
            return None;
        } else {
            out.push_str(&format!("bitcast<{}>({target})", a.ty(n)));
            at = k;
            i = k;
        }
    }
    out.push_str(&body[at..]);
    Some(out)
}

#[cfg(test)]
mod bitcast_alias_tests {
    use super::*;

    fn blocks() -> (RawArrayBlock, RawArrayBlock) {
        let pos = raw_array_block("\n  @align(16) outputPositions: array<vec4<f32>>,\n").unwrap();
        let nt = raw_array_block("\n  @align(16) outputPackedNT: array<vec4<u32>>,\n").unwrap();
        (pos, nt)
    }

    #[test]
    fn runtime_arrays_of_32_bit_elements_are_raw_blocks() {
        let (pos, nt) = blocks();
        assert_eq!((pos.member.as_str(), pos.scalar, pos.width), ("outputPositions", "f32", 4));
        assert_eq!((nt.scalar, nt.width), ("u32", 4));
        assert_eq!(raw_array_block("x: array<i32>,").map(|b| (b.scalar, b.width)), Some(("i32", 1)));
        assert!(raw_array_block("a: u32,\n b: array<u32>,").is_none());
        assert!(raw_array_block("a: array<Vertex>,").is_none());
    }

    #[test]
    fn alias_accesses_bitcast_the_carrier_elements() {
        let (pos, nt) = blocks();
        let body = "let _wt15 = (index + offsets[2i]);\n  P.outputPositions[_wt15] = vec4<f32>(p, 0.0f);\n  let a = P.outputPositions[i].x + P.outputPositions[P.outputPositions[0].w];\n  let n = arrayLength(&P.outputPositions);\n";
        let out = bitcast_alias_rewrite(body, "P", &pos, "N", &nt).unwrap();
        assert!(out.contains("N.outputPackedNT[_wt15] = bitcast<vec4<u32>>(vec4<f32>(p, 0.0f));"), "{out}");
        assert!(out.contains("let a = bitcast<f32>(N.outputPackedNT[i].x) + bitcast<vec4<f32>>(N.outputPackedNT[bitcast<f32>(N.outputPackedNT[0].w)]);"), "{out}");
        assert!(out.contains("arrayLength(&N.outputPackedNT)"), "{out}");
        assert!(!out.contains("P."), "{out}");
    }

    #[test]
    fn other_accesses_keep_the_blocks_apart() {
        let (pos, nt) = blocks();
        assert!(bitcast_alias_rewrite("P.outputPositions[i] += v;", "P", &pos, "N", &nt).is_none());
        assert!(bitcast_alias_rewrite("f(&P.outputPositions[i]);", "P", &pos, "N", &nt).is_none());
        assert!(bitcast_alias_rewrite("let x = P.outputPositions;", "P", &pos, "N", &nt).is_none());
        let narrow = raw_array_block("a: array<vec2<u32>>,").unwrap();
        assert!(bitcast_alias_rewrite("P.outputPositions[0] = v;", "P", &pos, "N", &narrow).is_none());
        // Other words containing the name are not accesses.
        assert_eq!(bitcast_alias_rewrite("let PQ = 1;", "P", &pos, "N", &nt).as_deref(), Some("let PQ = 1;"));
    }
}

/// Opening marker of a shadow lookup with two alternatives (see [`select_shadow_bias`]): `/*@wsb<tex>*/`.
pub fn shadow_bias_marker_open(tex: &str) -> String {
    format!("/*@wsb<{tex}>*/")
}
/// Separates the alternative with the comparison by hand from the one without it.
pub const SHADOW_BIAS_MARKER_ELSE: &str = "/*@wsb|*/";
/// Closes the alternatives.
pub const SHADOW_BIAS_MARKER_END: &str = "/*@wsb>*/";

/// Keeps, of every `/*@wsb<tex>*/ with /*@wsb|*/ without /*@wsb>*/` the translator emits for an implicit-LOD shadow lookup
/// of a 1D / 2D sampler, the alternative with the comparison by hand when `biased(tex)` (the sampler has a LOD bias in this
/// variant) and the plain hardware comparison otherwise, so that the code by hand is not in the module at all.
pub fn select_shadow_bias(body: &str, biased: impl Fn(&str) -> bool) -> String {
    let mut out = String::with_capacity(body.len());
    let mut rest = body;
    while let Some(at) = rest.find("/*@wsb<") {
        out.push_str(&rest[..at]);
        let after = &rest[at + "/*@wsb<".len()..];
        let parsed = after.find(">*/").and_then(|e| {
            let tex = &after[..e];
            let alts = &after[e + 3..];
            let mid = alts.find(SHADOW_BIAS_MARKER_ELSE)?;
            let end = alts.find(SHADOW_BIAS_MARKER_END)?;
            (mid < end).then(|| (tex, &alts[..mid], &alts[mid + SHADOW_BIAS_MARKER_ELSE.len()..end], &alts[end + SHADOW_BIAS_MARKER_END.len()..]))
        });
        let Some((tex, with, without, tail)) = parsed else {
            // (Not a marker of ours: kept as it is.)
            out.push_str("/*@wsb<");
            rest = after;
            continue;
        };
        out.push_str(if biased(tex) { with } else { without });
        rest = tail;
    }
    out.push_str(rest);
    out
}

#[cfg(test)]
mod shadow_bias_tests {
    use super::*;

    #[test]
    fn keeps_one_alternative_per_lookup() {
        let body = format!(
            "a;{}if (b) {{ v = m(t0); }} else {{ v = h(t0); }}{}v = h(t0);{} c;{}x = m(t1);{}x = h(t1);{} d;",
            shadow_bias_marker_open("t0"),
            SHADOW_BIAS_MARKER_ELSE,
            SHADOW_BIAS_MARKER_END,
            shadow_bias_marker_open("t1"),
            SHADOW_BIAS_MARKER_ELSE,
            SHADOW_BIAS_MARKER_END
        );
        assert_eq!(select_shadow_bias(&body, |_| false), "a;v = h(t0); c;x = h(t1); d;");
        assert_eq!(select_shadow_bias(&body, |t| t == "t1"), "a;v = h(t0); c;x = m(t1); d;");
        assert_eq!(select_shadow_bias(&body, |_| true), "a;if (b) { v = m(t0); } else { v = h(t0); } c;x = m(t1); d;");
        assert_eq!(select_shadow_bias("no markers", |_| true), "no markers");
    }
}
