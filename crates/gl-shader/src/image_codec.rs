//! Buffer-backed images: GL image formats (GL 4.6 table 8.26) without the WebGPU storage-texture access a shader
//! needs (read-write access for most formats, any access for the 8/16-bit, packed and 16-bit normalized formats
//! without 'texture-formats-tier1'), image atomics, and coherent / volatile images read and written by one stage.
//! Ports `src/glsl/image-codec.ts`.
//!
//! The texels of the bound level (all bound layers) are copied into a storage buffer before the draw / dispatch and
//! back afterwards (see GLContextDraw.prepareBufferedImages); the shader addresses them as 32-bit words and packs /
//! unpacks the texel format itself. Rows are 256-byte aligned (the copy pitch): byte offset of texel (x, y, z) is
//! (z * height + y) * pitch + x * texelBytes. Every access of a writable image is a 32-bit atomic, so stores are
//! visible to the other invocations of the draw (coherent) and sub-word texels never clobber their neighbours.
use std::sync::LazyLock;

use regex::Regex;

/// Formats WebGPU core can bind as read-only / write-only storage textures.
pub static CORE_STORAGE_FORMATS: &[&str] = &[
    "rgba8unorm", "rgba8snorm", "rgba8uint", "rgba8sint", "rgba16uint", "rgba16sint", "rgba16float",
    "r32uint", "r32sint", "r32float", "rg32uint", "rg32sint", "rg32float", "rgba32uint", "rgba32sint", "rgba32float",
];
/// Formats 'texture-formats-tier1' adds as read-only / write-only storage textures.
pub static TIER1_STORAGE: &[&str] = &[
    "r8unorm", "r8snorm", "r8uint", "r8sint", "rg8unorm", "rg8snorm", "rg8uint", "rg8sint", "r16uint", "r16sint", "r16float",
    "rg16uint", "rg16sint", "rg16float", "rgb10a2uint", "rgb10a2unorm", "rg11b10ufloat", "r16unorm", "r16snorm", "rg16unorm",
    "rg16snorm", "rgba16unorm", "rgba16snorm",
];
/// Formats 'texture-formats-tier2' makes read-write storage textures (r32* are read-write in core).
pub static TIER2_READ_WRITE: &[&str] = &[
    "r8unorm", "r8uint", "r8sint", "rgba8unorm", "rgba8uint", "rgba8sint", "r16uint", "r16sint", "r16float",
    "rgba16uint", "rgba16sint", "rgba16float", "rgba32uint", "rgba32sint", "rgba32float",
];

#[derive(Clone, Copy, Default, Debug)]
pub struct StorageCaps {
    pub tier1: bool,
    pub tier2: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ImageAccess {
    Read,
    Write,
    ReadWrite,
}

/// Whether a storage texture of `format` supports `access` natively.
pub fn native_image_access(format: &str, access: ImageAccess, caps: StorageCaps) -> bool {
    if access == ImageAccess::ReadWrite {
        return matches!(format, "r32uint" | "r32sint" | "r32float") || (caps.tier2 && TIER2_READ_WRITE.contains(&format));
    }
    CORE_STORAGE_FORMATS.contains(&format) || (caps.tier1 && TIER1_STORAGE.contains(&format))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FormatKind {
    Unorm,
    Snorm,
    Uint,
    Sint,
    Float,
    Ufloat,
}

#[derive(Clone, Debug)]
pub struct FormatDesc {
    pub kind: FormatKind,
    /// Bits of each stored channel (storage order, from bit 0 of the texel).
    pub bits: Vec<u32>,
    /// Stored channel of each component (r, g, b, a); default identity.
    pub swz: Option<Vec<usize>>,
}

static FORMAT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(r|rg|rgba)(8|16|32)(unorm|snorm|uint|sint|float)(-srgb)?$").unwrap());

/// Texel layout of a (color, uncompressed) GPU format; None when unknown.
pub fn image_format_desc(f: &str) -> Option<FormatDesc> {
    let d = |kind, bits: &[u32], swz: Option<&[usize]>| FormatDesc { kind, bits: bits.to_vec(), swz: swz.map(|s| s.to_vec()) };
    match f {
        "rgb10a2unorm" => return Some(d(FormatKind::Unorm, &[10, 10, 10, 2], None)),
        "rgb10a2uint" => return Some(d(FormatKind::Uint, &[10, 10, 10, 2], None)),
        "rg11b10ufloat" => return Some(d(FormatKind::Ufloat, &[11, 11, 10], None)),
        "bgra8unorm" | "bgra8unorm-srgb" => return Some(d(FormatKind::Unorm, &[8, 8, 8, 8], Some(&[2, 1, 0, 3]))),
        _ => {}
    }
    let m = FORMAT_RE.captures(f)?;
    let b: u32 = m[2].parse().ok()?;
    let kind = match &m[3] {
        "unorm" => FormatKind::Unorm,
        "snorm" => FormatKind::Snorm,
        "uint" => FormatKind::Uint,
        "sint" => FormatKind::Sint,
        _ => FormatKind::Float,
    };
    Some(FormatDesc { kind, bits: vec![b; m[1].len()], swz: None })
}

/// Bytes per texel of a format with a known layout (0 otherwise).
pub fn image_texel_bytes(f: &str) -> u32 {
    image_format_desc(f).map_or(0, |d| d.bits.iter().sum::<u32>() / 8)
}

/// Shared WGSL helpers (unsigned 10/11-bit floats, f32 -> f16 bits with overflow to infinity), as
/// `(name, WGSL)` pairs in the TS declaration order.
pub static IMAGE_CODEC_HELPERS: &[(&str, &str)] = &[
    (
        "_w_ufd",
        r"fn _w_ufd(r: u32, mb: u32) -> f32 {
  let e = r >> mb;
  let m = r & ((1u << mb) - 1u);
  if (e == 31u) { return bitcast<f32>(0x7f800000u | (m << (23u - mb))); }
  if (e == 0u) { return f32(m) * exp2(-14.0f - f32(mb)); }
  return bitcast<f32>(((e + 112u) << 23u) | (m << (23u - mb)));
}",
    ),
    (
        "_w_ufe",
        r"fn _w_ufe(x: f32, mb: u32) -> u32 {
  let b = bitcast<u32>(x);
  if ((b & 0x7f800000u) == 0x7f800000u) {
    if ((b & 0x007fffffu) != 0u) { return (31u << mb) | (1u << (mb - 1u)); }
    return select(31u << mb, 0u, (b >> 31u) != 0u);
  }
  if (!(x > 0.0f)) { return 0u; }
  let e = i32((b >> 23u) & 0xffu) - 127i;
  if (e > 15i) { return (30u << mb) | ((1u << mb) - 1u); }
  if (e < -14i) { return min(u32(x * exp2(14.0f + f32(mb))), (1u << mb) - 1u); }
  return (u32(e + 15i) << mb) | ((b & 0x007fffffu) >> (23u - mb));
}",
    ),
    (
        "_w_f16e",
        r"fn _w_f16e(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  let s = (b >> 16u) & 0x8000u;
  if ((b & 0x7f800000u) == 0x7f800000u) { return s | select(0x7c00u, 0x7e00u, (b & 0x007fffffu) != 0u); }
  if (abs(x) >= 65520.0f) { return s | 0x7c00u; }
  return pack2x16float(vec2<f32>(clamp(x, -65504.0f, 65504.0f), 0.0f)) & 0xffffu;
}",
    ),
];

/// `IMAGE_CODEC_HELPERS[name]`.
pub fn image_codec_helper(name: &str) -> Option<&'static str> {
    IMAGE_CODEC_HELPERS.iter().find(|(n, _)| *n == name).map(|(_, t)| *t)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BufElem {
    U32,
    I32,
}

/// Component type of the GLSL image.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ImageScalar {
    Float,
    Int,
    Uint,
}

pub struct BufferedImageCodeOptions<'a> {
    /// WGSL variable of the image (helper names derive from it).
    pub v: &'a str,
    /// Storage buffer variable holding the texels.
    pub buf: &'a str,
    /// Element type of the buffer (atomic<i32> only for r32i images with atomics).
    pub elem: BufElem,
    /// Whether the buffer elements are atomics (writable images); read-only images use plain words.
    pub atomic: bool,
    /// Texel layout of the buffer (the bound storage's format, or the unit's format for reinterpreted storage).
    pub codec: &'a str,
    /// Format qualifier of the image (value range of stores).
    pub declared: &'a str,
    /// Component type of the GLSL image.
    pub s: ImageScalar,
    /// WGSL expression of the image state record: vec4<u32>(width, height, layers, pitch | samples).
    pub state: &'a str,
    /// WGSL expression of the word of the buffer the image's texels start at (an image whose texels share the buffer with other
    /// images'); empty: the first.
    pub base: &'a str,
    pub load: bool,
    pub store: bool,
    /// `(n, words, pitch)`: the buffer in `n` storage buffers of `words` words each (`buf`, then `buf_k1` ..), rows of `pitch` bytes: an image
    /// larger than one binding.
    pub chunks: Option<(u32, u32, u32)>,
}

pub struct BufferedImageCode {
    pub code: Vec<String>,
    pub uses: Vec<String>,
}

fn max_u(b: u32) -> String {
    if b >= 32 {
        "0xffffffffu".to_string()
    } else {
        format!("{}u", (1u64 << b) - 1)
    }
}

fn add_use(uses: &mut Vec<String>, name: &str) {
    if !uses.iter().any(|u| u == name) {
        uses.push(name.to_string());
    }
}

/// WGSL helpers of a buffer-backed image: `_wil_<v>(p: vec3<u32>) -> vec4<T>` (load) and
/// `_wis_<v>(p: vec3<u32>, c: vec4<T>)` (store), p = (x, y, layer or depth). Bounds are checked by the caller.
/// Returns the functions and the names of the shared helpers they use.
pub fn buffered_image_code(o: &BufferedImageCodeOptions) -> BufferedImageCode {
    let d = image_format_desc(o.codec)
        .or_else(|| image_format_desc(o.declared))
        .unwrap_or(FormatDesc { kind: FormatKind::Uint, bits: vec![32], swz: None });
    let t = match o.s {
        ImageScalar::Float => "f32",
        ImageScalar::Int => "i32",
        ImageScalar::Uint => "u32",
    };
    let bytes: u32 = d.bits.iter().sum::<u32>() / 8;
    let words = (bytes / 4).max(1) as usize;
    let mut uses: Vec<String> = Vec::new();
    // Every access depends on the fence value _w_fz (zero, but only known once the accesses before the last
    // memoryBarrier() completed: see memoryBarrierCode) and feeds its result into _w_acc.
    let buf = o.buf;
    let mut code: Vec<String> = Vec::new();
    // (Words in several buffers: each access picks its buffer, WGSL having no pointer of a buffer chosen at run time.)
    if let Some((n, w, _)) = o.chunks.filter(|c| c.0 > 1) {
        let et = if o.elem == BufElem::I32 { "i32" } else { "u32" };
        let name = |c: u32| if c == 0 { buf.to_string() } else { format!("{buf}_k{c}") };
        let op = |f: &str, ret: &dyn Fn(&str) -> String, param: bool| -> String {
            let cases: String = (0..n).map(|c| format!(" case {c}u: {{ return {}; }}", ret(&name(c)))).collect();
            let p = if param { format!(", x: {et}") } else { String::new() };
            format!("fn _wck_{}_{f}(k: u32{p}) -> u32 {{ let c = k / {w}u; let j = k - c * {w}u; switch c {{{cases} default: {{ return 0u; }} }} }}", o.v)
        };
        if o.atomic {
            code.push(op("ld", &|b| format!("bitcast<u32>(atomicLoad(&{b}[j]))"), false));
            code.push(op("and", &|b| format!("bitcast<u32>(atomicAnd(&{b}[j], x))"), true));
            code.push(op("or", &|b| format!("bitcast<u32>(atomicOr(&{b}[j], x))"), true));
            code.push(op("xchg", &|b| format!("bitcast<u32>(atomicExchange(&{b}[j], x))"), true));
        } else {
            code.push(op("ld", &|b| format!("{b}[j]"), false));
        }
    }
    let chunked = o.chunks.is_some_and(|c| c.0 > 1);
    let ld = |k: &str| -> String {
        if chunked {
            format!("_wck_{}_ld({k} + _w_fz)", o.v)
        } else if o.atomic {
            format!("bitcast<u32>(atomicLoad(&{buf}[{k} + _w_fz]))")
        } else {
            format!("{buf}[{k} + _w_fz]")
        }
    };
    let to_elem = |x: &str| -> String {
        if o.elem == BufElem::I32 {
            format!("bitcast<i32>({x})")
        } else {
            x.to_string()
        }
    };
    let mut offs: Vec<u32> = Vec::new();
    let mut a = 0;
    for b in &d.bits {
        offs.push(a);
        a += b;
    }
    let head = [
        format!("  let d = {};", o.state),
        match o.chunks {
            Some((_, _, pitch)) => format!("  let o = (p.z * d.y + p.y) * {pitch}u + p.x * {bytes}u;"),
            None => format!("  let o = (p.z * d.y + p.y) * (d.w & 0xffffff00u) + p.x * {bytes}u;"),
        },
        if o.base.is_empty() { "  let k = o >> 2u;".to_string() } else { format!("  let k = (o >> 2u) + {};", o.base) },
    ];
    let decl = image_format_desc(o.declared);
    let comp_chan = |i: usize| d.swz.as_ref().map_or(i, |s| s[i]);
    if o.load {
        let mut lines: Vec<String> = head.to_vec();
        for w in 0..words {
            let k = if w != 0 { format!("k + {w}u") } else { "k".to_string() };
            let sh = if bytes < 4 { " >> ((o & 3u) * 8u)" } else { "" };
            lines.push(format!("  let w{w} = {}{sh};", ld(&k)));
        }
        let ws: Vec<String> = (0..words).map(|w| format!("w{w}")).collect();
        lines.push(format!("  _w_acc = _w_acc | {};", ws.join(" | ")));
        let mut chan = |c: usize| -> String {
            let b = d.bits[c];
            let off = offs[c];
            let w = format!("w{}", off >> 5);
            let o32 = off & 31;
            let raw = if b == 32 { w.clone() } else { format!("extractBits({w}, {o32}u, {b}u)") };
            let (v, k): (String, &str) = match d.kind {
                FormatKind::Unorm => (format!("(f32({raw}) / {}.0f)", (1u64 << b) - 1), "f32"),
                FormatKind::Snorm => (
                    format!(
                        "max(f32(extractBits(bitcast<i32>({w}), {o32}u, {b}u)) / {}.0f, -1.0f)",
                        (1u64 << (b - 1)) - 1
                    ),
                    "f32",
                ),
                FormatKind::Uint => (raw, "u32"),
                FormatKind::Sint => (
                    if b == 32 {
                        format!("bitcast<i32>({w})")
                    } else {
                        format!("extractBits(bitcast<i32>({w}), {o32}u, {b}u)")
                    },
                    "i32",
                ),
                FormatKind::Float => (
                    if b == 32 { format!("bitcast<f32>({w})") } else { format!("unpack2x16float({raw}).x") },
                    "f32",
                ),
                FormatKind::Ufloat => {
                    add_use(&mut uses, "_w_ufd");
                    (format!("_w_ufd({raw}, {}u)", b - 5), "f32")
                }
            };
            if k == t {
                v
            } else {
                format!("{t}({v})")
            }
        };
        let comps: Vec<String> = (0..4)
            .map(|i| {
                let c = comp_chan(i);
                if c < d.bits.len() {
                    chan(c)
                } else if i == 3 {
                    match t {
                        "f32" => "1.0f",
                        "i32" => "1i",
                        _ => "1u",
                    }
                    .to_string()
                } else {
                    match t {
                        "f32" => "0.0f",
                        "i32" => "0i",
                        _ => "0u",
                    }
                    .to_string()
                }
            })
            .collect();
        code.push(format!(
            "fn _wil_{}(p: vec3<u32>) -> vec4<{t}> {{\n{}\n  return vec4<{t}>({});\n}}",
            o.v,
            lines.join("\n"),
            comps.join(", ")
        ));
    }
    if o.store {
        let mut lines: Vec<String> = head.to_vec();
        let mut acc: Vec<Vec<String>> = vec![Vec::new(); words];
        for i in 0..4 {
            let c = comp_chan(i);
            if c >= d.bits.len() {
                continue;
            }
            let b = d.bits[c];
            let off = offs[c];
            let mut x = format!("c.{}", ['x', 'y', 'z', 'w'][i]);
            let f = |s: &str| -> String {
                if t == "f32" {
                    s.to_string()
                } else {
                    format!("f32({s})")
                }
            };
            // A storage format other than the declared one (fallback storage): values keep the declared range.
            if let Some(dc) = &decl {
                if dc.kind == FormatKind::Unorm && d.kind != FormatKind::Unorm {
                    x = format!("clamp({}, 0.0f, 1.0f)", f(&x));
                }
                if dc.kind == FormatKind::Snorm && d.kind != FormatKind::Snorm {
                    x = format!("clamp({}, -1.0f, 1.0f)", f(&x));
                }
            }
            let e: String = match d.kind {
                FormatKind::Unorm => format!("u32(round(clamp({}, 0.0f, 1.0f) * {}.0f))", f(&x), (1u64 << b) - 1),
                FormatKind::Snorm => format!(
                    "(bitcast<u32>(i32(round(clamp({}, -1.0f, 1.0f) * {}.0f))) & {})",
                    f(&x),
                    (1u64 << (b - 1)) - 1,
                    max_u(b)
                ),
                FormatKind::Uint => {
                    let u = match t {
                        "u32" => x.clone(),
                        "i32" => format!("bitcast<u32>({x})"),
                        _ => format!("u32({x})"),
                    };
                    if b == 32 {
                        u
                    } else {
                        format!("min({u}, {})", max_u(b))
                    }
                }
                FormatKind::Sint => {
                    let s = match t {
                        "i32" => x.clone(),
                        "u32" => format!("bitcast<i32>({x})"),
                        _ => format!("i32({x})"),
                    };
                    if b == 32 {
                        format!("bitcast<u32>({s})")
                    } else {
                        format!(
                            "(bitcast<u32>(clamp({s}, {}i, {}i)) & {})",
                            -(1i64 << (b - 1)),
                            (1i64 << (b - 1)) - 1,
                            max_u(b)
                        )
                    }
                }
                FormatKind::Float => {
                    if b == 32 {
                        format!("bitcast<u32>({})", f(&x))
                    } else {
                        add_use(&mut uses, "_w_f16e");
                        format!("_w_f16e({})", f(&x))
                    }
                }
                FormatKind::Ufloat => {
                    add_use(&mut uses, "_w_ufe");
                    format!("_w_ufe({}, {}u)", f(&x), b - 5)
                }
            };
            let sh = off & 31;
            acc[(off >> 5) as usize].push(if sh != 0 { format!("({e} << {sh}u)") } else { e });
        }
        let joined = |v: &Vec<String>| -> String {
            let j = v.join(" | ");
            if j.is_empty() {
                "0u".to_string()
            } else {
                j
            }
        };
        if bytes < 4 {
            let mask = max_u(bytes * 8);
            lines.push("  let sh = (o & 3u) * 8u;".to_string());
            lines.push(format!("  let m = {mask} << sh;"));
            lines.push(format!("  let v = (({}) << sh) & m;", joined(&acc[0])));
            if chunked {
                lines.push(format!("  _w_acc = _w_acc | _wck_{}_and(k + _w_fz, {});", o.v, to_elem("~m")));
                lines.push(format!("  _w_acc = _w_acc | _wck_{}_or(k + _w_fz, {});", o.v, to_elem("v")));
            } else {
                lines.push(format!("  _w_acc = _w_acc | bitcast<u32>(atomicAnd(&{buf}[k + _w_fz], {}));", to_elem("~m")));
                lines.push(format!("  _w_acc = _w_acc | bitcast<u32>(atomicOr(&{buf}[k + _w_fz], {}));", to_elem("v")));
            }
        } else {
            // Exchanges rather than stores: their results complete the fence of the next memoryBarrier().
            for (w, parts) in acc.iter().enumerate() {
                let k = if w != 0 { format!("k + {w}u") } else { "k".to_string() };
                if chunked {
                    lines.push(format!("  _w_acc = _w_acc | _wck_{}_xchg({k} + _w_fz, {});", o.v, to_elem(&joined(parts))));
                } else {
                    lines.push(format!(
                        "  _w_acc = _w_acc | bitcast<u32>(atomicExchange(&{buf}[{k} + _w_fz], {}));",
                        to_elem(&joined(parts))
                    ));
                }
            }
        }
        code.push(format!("fn _wis_{}(p: vec3<u32>, c: vec4<{t}>) {{\n{}\n}}", o.v, lines.join("\n")));
    }
    BufferedImageCode { code, uses }
}

/// Module-scope state of the memory barriers of buffer-backed images: WGSL has no memory fence, and relaxed atomics
/// to different words may be observed out of order. Every access of a buffer-backed image feeds its result into
/// _w_acc and indexes its buffer with _w_fz; memoryBarrier() sets _w_fz = _w_acc * _w_fsrc(), zero at run time but
/// unknown to the compilers (bit 7 of an image state record's pitch | samples word), so the accesses after the
/// barrier only issue once those before it completed.
pub fn memory_fence_decls(state: Option<&str>, zero: Option<&str>) -> Vec<String> {
    let src = match state.filter(|s| !s.is_empty()) {
        Some(s) => format!("({s}.w >> 7u) & 1u"),
        None => zero.unwrap_or("0u").to_string(),
    };
    vec![
        "var<private> _w_acc: u32;".to_string(),
        "var<private> _w_fz: u32;".to_string(),
        format!("fn _w_fsrc() -> u32 {{ return {src}; }}"),
        // Atomic words of coherent buffer members (LayoutEmitter.wordLoad / wordStore).
        "fn _w_fl(v: u32) -> u32 { _w_acc = _w_acc | v; return v; }".to_string(),
        "fn _w_fli(v: i32) -> i32 { _w_acc = _w_acc | bitcast<u32>(v); return v; }".to_string(),
    ]
}
