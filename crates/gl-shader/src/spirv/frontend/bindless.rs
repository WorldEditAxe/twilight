//! The arrays of sampled images (and samplers) a pipeline has more of than WebGPU binds: no texture is bound for them. Their texels are
//! words of one storage buffer (`vk_bl`) and their descriptors records of another (`vk_blt`), which the engine fills for each draw and
//! dispatch; every lookup is made by `bindless.wgsl`. So an element can be an image of any size, format, dimension and sample count, an
//! array can be as long as the descriptor set, and any index picks any element.
//!
//! A handle of such an array is one [`Handle`] whose `tex` names the table of its descriptors (`_BLK_<set>_<binding>_T`, a constant the
//! linker declares: see `vk_shader::link`) and whose `layer` is [`BINDLESS_LAYER`], with the element in the handle value's `dyn_`. Its `smp`
//! names the table of the sampler, and after a `|` the code of the sampler's element when it is not the image's.

use crate::spirv::spirv::{Instruction, Op};
use crate::translator::stage_types::ShaderStage;
use crate::translator::symbols::Handle;
use crate::types::{GType, SamplerDim, SampledKind, ScalarKind};

use super::base::SpirvFrontend;
use super::ir::{fail, rep_nat, HandleVal, PKind, Ptr, RawPtr, SType, Val, R};
use super::varptr::BDA;

/// The `layer` of a handle of a bindless array.
pub const BINDLESS_LAYER: u32 = u32::MAX;

/// The sampling library the module uses.
pub const LIBRARY: &str = include_str!("bindless.wgsl");

/// The prefix of the lookups of the sampled images of the dimension `dim` and the sampled type `kind`: `_blv<dim code><f|i|u>_` (a copy
/// of the lookups of [`LIBRARY`] that knows them, which [`library`] adds to a module that calls it).
///
/// A view's type matches the dimension of the shader's image type, and its format's numeric type the image's sampled type (Vulkan's
/// compatibility rules), so the lookup need not read either from the descriptor: knowing them, a driver's compiler drops the paths of
/// the other dimensions (cube faces, 3D filters), the filters and level blends of the integers, and the decoding of the formats of the
/// other numeric types. A lookup's code is inlined at each lookup of the shader, and a pipeline of hundreds of lookups took a driver's
/// compiler a minute and 2 GB with the general ones (the CTS's descriptor heap tests of 4096 sampled images), less than half with these.
fn lookup_prefix(dim: SamplerDim, kind: SampledKind) -> String {
    let d = match dim {
        SamplerDim::D1 => 0,
        SamplerDim::D3 => 2,
        SamplerDim::Cube => 3,
        SamplerDim::D2 | SamplerDim::Rect | SamplerDim::Buffer => 1,
    };
    let k = match kind {
        SampledKind::Float => 'f',
        SampledKind::Int => 'i',
        SampledKind::Uint => 'u',
    };
    format!("_blv{d}{k}_")
}

/// The format codes of `_bl_decode` of the integers a shader reads as signed (`i`) or unsigned (`u`) integers (the integer
/// formats, and the stencil plane); a view of another format is not one such a shader may read.
const SINT_CODES: [u32; 9] = [4, 8, 13, 17, 22, 27, 32, 35, 38];
const UINT_CODES: [u32; 11] = [3, 7, 12, 16, 21, 26, 31, 34, 37, 41, 47];

/// The top-level items of a WGSL library: (the function's name, or `None` for the text between functions, and the text).
fn library_items(lib: &str) -> Vec<(Option<String>, String)> {
    let mut items: Vec<(Option<String>, String)> = Vec::new();
    let mut lines = lib.split_inclusive('\n').peekable();
    while let Some(line) = lines.next() {
        if let Some(rest) = line.strip_prefix("fn ") {
            let name = rest.split('(').next().unwrap_or_default().to_string();
            let mut text = line.to_string();
            // (A function of one line ends on it; the others at the line `}`.)
            if line.matches('{').count() != line.matches('}').count() {
                for l in lines.by_ref() {
                    text.push_str(l);
                    if l.trim_end() == "}" {
                        break;
                    }
                }
            }
            items.push((Some(name), text));
        } else {
            match items.last_mut() {
                Some((None, t)) => t.push_str(line),
                _ => items.push((None, line.to_string())),
            }
        }
    }
    items
}

/// `_bl_decode` with only the cases of the format codes `codes` (the others decode as the default: zeros).
fn decode_of(text: &str, codes: &[u32]) -> String {
    let mut out = String::new();
    let mut lines = text.split_inclusive('\n');
    while let Some(line) = lines.next() {
        let t = line.trim_start();
        let Some(labels) = t.strip_prefix("case ") else {
            out.push_str(line);
            continue;
        };
        let mut case = line.to_string();
        let depth = |s: &str| s.matches('{').count() as i64 - s.matches('}').count() as i64;
        let mut open = depth(line);
        while open > 0 {
            let Some(l) = lines.next() else { break };
            case.push_str(l);
            open += depth(l);
        }
        let labels = labels.split('{').next().unwrap_or_default();
        if labels.split(',').any(|c| c.trim().trim_end_matches('u').parse::<u32>().is_ok_and(|c| codes.contains(&c))) {
            out.push_str(&case);
        }
    }
    out
}

/// The lookups of [`LIBRARY`] of the prefix `prefix` (see [`lookup_prefix`]): the functions that read the image's dimension, its kind of
/// texels or its format, renamed, with those known.
fn lookup_variant(prefix: &str) -> String {
    let b = prefix.as_bytes();
    let (dim, kind) = (b[4] - b'0', b[5]);
    let items = library_items(LIBRARY);
    let calls = |text: &str, name: &str| text.contains(&format!("{name}("));
    // The functions that depend on what the variant knows: those three, and their callers.
    let mut dependent: Vec<String> = vec!["_bl_dim".into(), "_bl_int".into(), "_bl_decode".into()];
    loop {
        let more: Vec<String> = items
            .iter()
            .filter_map(|(n, t)| n.as_ref().filter(|n| !dependent.contains(n) && dependent.iter().any(|d| calls(t, d))).cloned())
            .collect();
        if more.is_empty() {
            break;
        }
        dependent.extend(more);
    }
    let call = regex::Regex::new(r"(^|[^A-Za-z0-9_])_bl_([A-Za-z0-9_]+)\(").expect("regex");
    let mut out = String::new();
    for (name, text) in &items {
        let Some(name) = name.as_ref().filter(|n| dependent.contains(n)) else { continue };
        let text = match name.as_str() {
            "_bl_dim" => format!("fn _bl_dim(t: u32) -> u32 {{ return {dim}u; }}\n"),
            "_bl_int" => format!("fn _bl_int(t: u32) -> bool {{ return {}; }}\n", kind != b'f'),
            "_bl_decode" if kind == b'i' => decode_of(text, &SINT_CODES),
            "_bl_decode" if kind == b'u' => decode_of(text, &UINT_CODES),
            _ => text.clone(),
        };
        let renamed = call.replace_all(&text, |c: &regex::Captures| {
            if dependent.iter().any(|d| d[4..] == c[2]) {
                format!("{}{prefix}{}(", &c[1], &c[2])
            } else {
                c[0].to_string()
            }
        });
        out.push_str(&renamed.replacen(&format!("fn {name}("), &format!("fn {prefix}{}(", &name[4..]), 1));
    }
    out
}

/// [`LIBRARY`], with the lookup variants the module `text` calls (see [`lookup_prefix`]).
pub fn library(text: &str) -> String {
    let mut out = LIBRARY.to_string();
    let mut seen: Vec<&str> = Vec::new();
    let mut at = 0;
    while let Some(i) = text[at..].find("_blv") {
        let s = at + i;
        at = s + 4;
        let Some(p) = text.get(s..s + 7) else { break };
        let b = p.as_bytes();
        if (b'0'..=b'3').contains(&b[4]) && matches!(b[5], b'f' | b'i' | b'u') && b[6] == b'_' && !seen.contains(&p) {
            seen.push(p);
            out.push_str(&lookup_variant(p));
        }
    }
    out
}

/// The texel lookups of the storage images and storage texel buffers of a bindless array: what the module adds to [`LIBRARY`] when it has
/// them. (A storage image's texels are decoded as a sampled image's are, from the words of the arena.)
pub fn storage_library() -> String {
    let start = LIBRARY.find("fn _bl_decode(").unwrap_or(0);
    let end = LIBRARY.find("// The texel (x, y) of the level").unwrap_or(LIBRARY.len());
    let decode = LIBRARY[start..end].replace("_bl_decode", "_bls_decode");
    let decode = regex::Regex::new(r"vk_bl\[([^\]]*)\]").map(|r| r.replace_all(&decode, "bda_ld($1)").into_owned()).unwrap_or(decode);
    format!("{decode}{}", include_str!("bindless_storage.wgsl"))
}

/// The name of the constant of the table of a binding: `T` its textures, `S` its samplers, `B` its storage buffers, `I` its storage images.
pub fn table_name(set: u32, binding: u32, kind: char) -> String {
    format!("_BLK_{set}_{binding}_{kind}")
}

impl Handle {
    /// Whether the handle is of a bindless array.
    pub fn is_bindless(&self) -> bool {
        self.layer == Some(BINDLESS_LAYER)
    }
}

impl SpirvFrontend {
    /// Whether an array of `count` descriptors of the texture type `sg` is bindless (`TranslateFeatures::pool_textures_from`, and arrays
    /// too long to have a handle for each element whatever the pipeline binds).
    pub(crate) fn bindless_texture(&self, count: i64, set: u32, binding: u32) -> bool {
        if self.env != crate::translator::stage_types::SpirvEnv::Vulkan || self.features.pool_excluded.contains(set, binding) {
            return false;
        }
        let from = i64::from(self.features.pool_textures_from);
        (from > 0 && count >= from) || count >= crate::translator::stage_types::BINDLESS_ALWAYS_FROM
    }

    /// The handle of a bindless array of images, of combined image samplers (`sampler`) or of samplers alone.
    pub(crate) fn bindless_handle(&mut self, set: u32, binding: u32, texture: bool, sampler: bool) -> Handle {
        self.uses_bindless = true;
        Handle {
            tex: if texture { table_name(set, binding, 'T') } else { String::new() },
            smp: if sampler { table_name(set, binding, 'S') } else { String::new() },
            layer: Some(BINDLESS_LAYER),
        }
    }

    /// The pair of the bindless image `img` and the sampler `smp` (bindless or not).
    pub(crate) fn bindless_pair(&mut self, img: &HandleVal, smp: &HandleVal) -> R<HandleVal> {
        let first = smp.handles.first().ok_or_else(|| crate::error::CompileError::internal("a sampler without a handle"))?;
        let (table, element) = if first.is_bindless() {
            (first.smp.clone(), smp.dyn_.clone().unwrap_or_else(|| "0i".to_string()))
        } else {
            // (A sampler that is bound for other lookups too: its descriptors have a table of their own.)
            let d = self.descriptors.iter().find(|d| d.var == first.smp).ok_or_else(|| crate::error::CompileError::internal("a sampler without a descriptor"))?;
            let (set, binding, element) = (d.set, d.binding, d.element);
            self.uses_bindless = true;
            self.bindless_samplers.insert((set, binding));
            (table_name(set, binding, 'S'), smp.dyn_.clone().unwrap_or_else(|| format!("{element}i")))
        };
        let tex = img.handles.first().map(|h| h.tex.clone()).unwrap_or_default();
        Ok(HandleVal { gt: img.gt.clone(), handles: vec![Handle { tex, smp: format!("{table}|{element}"), layer: Some(BINDLESS_LAYER) }], dyn_: img.dyn_.clone() })
    }

    /// The word of the descriptor of the image of `h`, and of its sampler: declared once as the lookup's lets.
    fn bindless_records(&mut self, h: &HandleVal, id: u32) -> R<(String, String)> {
        let first = h.handles.first().ok_or_else(|| crate::error::CompileError::internal("an image without a handle"))?;
        let index = h.dyn_.clone().unwrap_or_else(|| "0i".to_string());
        let t = format!("blt{id}");
        self.emit(&format!("let {t} = _bl_t({}, u32({index}));", first.tex));
        let s = format!("bls{id}");
        let (table, element) = match first.smp.split_once('|') {
            Some((table, element)) => (table.to_string(), element.to_string()),
            None => (first.smp.clone(), index),
        };
        if table.is_empty() {
            self.emit(&format!("let {s} = 0u;"));
        } else {
            self.emit(&format!("let {s} = _bl_s({table}, u32({element}));"));
        }
        Ok((t, s))
    }

    /// The coordinates of a lookup as (`vec3<f32>` for `_bl_*`, the array layer), from the code of the coordinate vector of `comps` components.
    fn bindless_coords(code: &str, comps: i64, dim: SamplerDim, arrayed: bool) -> (String, String) {
        let c = |i: i64| if comps == 1 { code.to_string() } else { format!("({code})[{i}]") };
        let n = match dim {
            SamplerDim::D1 | SamplerDim::Buffer => 1,
            SamplerDim::D3 | SamplerDim::Cube => 3,
            _ => 2,
        };
        let v = match n {
            1 => format!("vec3<f32>({}, 0.0f, 0.0f)", c(0)),
            2 => format!("vec3<f32>({}, {}, 0.0f)", c(0), c(1)),
            _ => format!("vec3<f32>({}, {}, {})", c(0), c(1), c(2)),
        };
        (v, if arrayed { c(n) } else { "0.0f".to_string() })
    }

    fn bindless_vec3(&mut self, id: u32, dim: SamplerDim) -> R<String> {
        let code = self.operand_code(id)?;
        let t = self.type_of(id)?;
        let comps = self.comp_count(t)?;
        Ok(Self::bindless_coords(&code, comps, dim, false).0)
    }

    fn bindless_offset(&mut self, id: Option<u32>) -> R<String> {
        let Some(id) = id else { return Ok("vec3<i32>(0)".to_string()) };
        let code = self.as_kind(id, ScalarKind::Int)?;
        let t = self.type_of(id)?;
        Ok(match self.comp_count(t)? {
            1 => format!("vec3<i32>({code}, 0, 0)"),
            2 => format!("vec3<i32>(({code}).x, ({code}).y, 0)"),
            _ => format!("vec3<i32>(({code}).x, ({code}).y, ({code}).z)"),
        })
    }

    /// An image instruction on a handle of a bindless array.
    pub(crate) fn emit_bindless_image(&mut self, ins: &Instruction, op: u32, sparse: bool, h: &HandleVal) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        if matches!(h.gt, GType::Image(_)) {
            return self.emit_bindless_storage(ins, op, h);
        }
        let (dim, arrayed, shadow, multisampled, kind) = match &h.gt {
            GType::Sampler(s) => (s.dim, s.arrayed, s.shadow, s.ms, s.s),
            _ => return fail("an image of a bindless array that is not a sampled image"),
        };
        let _ = (shadow, multisampled);
        let (t, s) = self.bindless_records(h, id)?;
        let lk = lookup_prefix(dim, kind);
        let from = match kind {
            SampledKind::Float => ScalarKind::Float,
            SampledKind::Int => ScalarKind::Int,
            SampledKind::Uint => ScalarKind::Uint,
        };
        let bits_as = |code: String| match kind {
            SampledKind::Float => format!("bitcast<vec4<f32>>({code})"),
            SampledKind::Int => format!("bitcast<vec4<i32>>({code})"),
            SampledKind::Uint => code,
        };
        // The result: the code and its kind and component count.
        let (code, from, n): (String, ScalarKind, i64) = match op {
            Op::ImageSampleImplicitLod | Op::ImageSampleExplicitLod | Op::ImageSampleDrefImplicitLod | Op::ImageSampleDrefExplicitLod | Op::ImageSampleProjImplicitLod
            | Op::ImageSampleProjExplicitLod | Op::ImageSampleProjDrefImplicitLod | Op::ImageSampleProjDrefExplicitLod => {
                let dref = matches!(op, Op::ImageSampleDrefImplicitLod | Op::ImageSampleDrefExplicitLod | Op::ImageSampleProjDrefImplicitLod | Op::ImageSampleProjDrefExplicitLod);
                let proj = matches!(op, Op::ImageSampleProjImplicitLod | Op::ImageSampleProjExplicitLod | Op::ImageSampleProjDrefImplicitLod | Op::ImageSampleProjDrefExplicitLod);
                let o = self.img_operands(w, if dref { 5 } else { 4 })?;
                let coord = self.float_code(w[3])?;
                let ct = self.type_of(w[3])?;
                let comps = self.comp_count(ct)?;
                let p = format!("blc{id}");
                self.emit(&format!("let {p} = {coord};"));
                let mut reference = if dref { self.operand_code(w[4])? } else { "0.0f".to_string() };
                let mut at = p.clone();
                let mut comps_at = comps;
                if proj {
                    let q = format!("{p}[{}]", comps - 1);
                    reference = format!("({reference} / {q})");
                    at = format!("({p} / {q})");
                    comps_at = comps;
                }
                let (c, a) = Self::bindless_coords(&at, comps_at, dim, arrayed);
                let offset = self.bindless_offset(o.offset)?;
                let cmp = if dref { "true" } else { "false" };
                let call = if let Some(lod) = o.lod {
                    let l = self.float_code(lod)?;
                    format!("{lk}lod({t}, {s}, {c}, {a}, {l}, {offset}, {cmp}, {reference})")
                } else {
                    let (dx, dy) = if let Some(dx) = o.dx {
                        (self.bindless_vec3(dx, dim)?, self.bindless_vec3(o.dy.unwrap_or(0), dim)?)
                    } else if self.stage == ShaderStage::Fragment {
                        (format!("dpdx({c})"), format!("dpdy({c})"))
                    } else {
                        ("vec3<f32>(0.0f)".to_string(), "vec3<f32>(0.0f)".to_string())
                    };
                    let bias = match o.bias {
                        Some(b) => self.float_code(b)?,
                        None => "0.0f".to_string(),
                    };
                    let min_lod = match o.min_lod {
                        Some(m) => self.float_code(m)?,
                        None => "-1000.0f".to_string(),
                    };
                    format!("{lk}grad({t}, {s}, {c}, {a}, {dx}, {dy}, {bias}, {min_lod}, {offset}, {cmp}, {reference})")
                };
                if dref {
                    (format!("bitcast<f32>(({call}).x)"), ScalarKind::Float, 1)
                } else {
                    (bits_as(call), from, 4)
                }
            }
            Op::ImageFetch => {
                let o = self.img_operands(w, 4)?;
                let at = self.as_kind(w[3], ScalarKind::Int)?;
                let ct = self.type_of(w[3])?;
                let comps = self.comp_count(ct)?;
                let e = |i: i64| if comps == 1 { at.clone() } else { format!("({at})[{i}]") };
                if dim == SamplerDim::Buffer {
                    (bits_as(format!("{lk}fetch_buffer({t}, {at})")), from, 4)
                } else {
                    let n = match dim {
                        SamplerDim::D1 => 1,
                        SamplerDim::D3 | SamplerDim::Cube => 3,
                        _ => 2,
                    };
                    let (i, ly) = match (n, arrayed || dim == SamplerDim::Cube) {
                        (1, false) => (format!("vec3<i32>({}, 0, 0)", e(0)), "0".to_string()),
                        (1, true) => (format!("vec3<i32>({}, 0, 0)", e(0)), e(1)),
                        (2, false) => (format!("vec3<i32>({}, {}, 0)", e(0), e(1)), "0".to_string()),
                        (2, true) => (format!("vec3<i32>({}, {}, 0)", e(0), e(1)), e(2)),
                        (_, false) => (format!("vec3<i32>({}, {}, {})", e(0), e(1), e(2)), "0".to_string()),
                        (_, true) => (format!("vec3<i32>({}, {}, 0)", e(0), e(1)), e(2)),
                    };
                    let lod = match o.lod {
                        Some(l) => self.as_kind(l, ScalarKind::Int)?,
                        None => "0".to_string(),
                    };
                    let sample = match o.sample {
                        Some(n) => self.as_kind(n, ScalarKind::Int)?,
                        None => "0".to_string(),
                    };
                    let offset = self.bindless_offset(o.offset)?;
                    (bits_as(format!("{lk}fetch({t}, ({i}) + {offset}, {ly}, {lod}, {sample})")), from, 4)
                }
            }
            Op::ImageGather | Op::ImageDrefGather => {
                let o = self.img_operands(w, 5)?;
                let coord = self.float_code(w[3])?;
                let ct = self.type_of(w[3])?;
                let comps = self.comp_count(ct)?;
                let p = format!("blc{id}");
                self.emit(&format!("let {p} = {coord};"));
                let (c, a) = Self::bindless_coords(&p, comps, dim, arrayed);
                let dref = op == Op::ImageDrefGather;
                let (comp, reference) = if dref { ("0u".to_string(), self.operand_code(w[4])?) } else { (format!("u32({})", self.operand_code(w[4])?), "0.0f".to_string()) };
                let offsets = if let Some(c4) = o.offsets {
                    let code = self.operand_code(c4)?;
                    format!("array<vec2<i32>, 4>(vec2<i32>(({code})[0]), vec2<i32>(({code})[1]), vec2<i32>(({code})[2]), vec2<i32>(({code})[3]))")
                } else if let Some(off) = o.offset {
                    let code = self.bindless_offset(Some(off))?;
                    format!("array<vec2<i32>, 4>(({code}).xy, ({code}).xy, ({code}).xy, ({code}).xy)")
                } else {
                    "array<vec2<i32>, 4>(vec2<i32>(0), vec2<i32>(0), vec2<i32>(0), vec2<i32>(0))".to_string()
                };
                let l = match o.lod {
                    Some(l) => self.float_code(l)?,
                    None => "0.0f".to_string(),
                };
                let call = format!("{lk}gather({t}, {s}, {c}, {a}, {comp}, {offsets}, {}, {reference}, {l})", if dref { "true" } else { "false" });
                if dref {
                    (format!("bitcast<vec4<f32>>({call})"), ScalarKind::Float, 4)
                } else {
                    (bits_as(call), from, 4)
                }
            }
            Op::ImageQuerySizeLod | Op::ImageQuerySize => {
                let lod = if op == Op::ImageQuerySizeLod { self.as_kind(w[3], ScalarKind::Int)? } else { "0".to_string() };
                let q = format!("{lk}size({t}, {lod})");
                let code = if dim == SamplerDim::Buffer {
                    format!("i32(vk_blt[{t} + 5u])")
                } else {
                    match (dim, arrayed) {
                        (SamplerDim::D1, false) => format!("{q}.x"),
                        (SamplerDim::D1, true) => format!("{q}.xw"),
                        (SamplerDim::D3, _) => format!("{q}.xyz"),
                        (_, true) => format!("{q}.xyw"),
                        _ => format!("{q}.xy"),
                    }
                };
                let n = match (dim, arrayed) {
                    (SamplerDim::Buffer, _) | (SamplerDim::D1, false) => 1,
                    (SamplerDim::D1, true) => 2,
                    (SamplerDim::D3, _) | (_, true) => 3,
                    _ => 2,
                };
                (code, ScalarKind::Int, n)
            }
            Op::ImageQueryLevels => (format!("i32(vk_blt[{t} + 6u])"), ScalarKind::Int, 1),
            Op::ImageQuerySamples => (format!("i32(vk_blt[{t} + 9u])"), ScalarKind::Int, 1),
            Op::ImageQueryLod => {
                let coord = self.float_code(w[3])?;
                let ct = self.type_of(w[3])?;
                let comps = self.comp_count(ct)?;
                let p = format!("blc{id}");
                self.emit(&format!("let {p} = {coord};"));
                let (c, _) = Self::bindless_coords(&p, comps, dim, false);
                (format!("{lk}qlod({t}, {s}, {c}, dpdx({c}), dpdy({c}))"), ScalarKind::Float, 2)
            }
            _ => return fail("an image instruction that a bindless array of images has no lookup for"),
        };
        if sparse {
            // (The elements of such an array are read whole: every texel has an answer, and is resident.)
            let SType::Struct { members } = self.t(rt)? else { return Err(crate::error::CompileError::internal("the result of a sparse lookup is no struct")) };
            let texel_type = members.get(1).copied().unwrap_or(0);
            let head = self.wt(rt)?;
            let code = if matches!(self.t(texel_type)?, SType::Vector { .. }) { code } else { format!("({code}).x") };
            let texel = self.to_result(&code, from, texel_type)?;
            return self.def(id, rt, &format!("{head}(0i, {texel})"));
        }
        let rt_t = self.t(rt)?;
        let want = self.comp_count(rt)?;
        let mut c = code;
        if !matches!(rt_t, SType::Vector { .. }) && n > 1 {
            c = format!("({c}).x");
        } else if matches!(rt_t, SType::Vector { .. }) && want < n {
            c = format!("({c}).{}", &"xyzw"[..want as usize]);
        }
        let c = self.to_result(&c, from, rt)?;
        self.def(id, rt, &c)
    }

    /// The element `index` of a very long array of storage buffers: a pointer into the arena, where the descriptor's address says.
    pub(crate) fn bindless_block_element(&mut self, table: &str, index: &str, pointee: u32) -> Ptr {
        let (v, n, r) = (self.tr.fresh("bb"), self.tr.fresh("bn"), self.tr.fresh("br"));
        self.emit(&format!("let {r} = _bl_b({table}, u32({index}));"));
        self.emit(&format!("let {v} = vk_blt[{r}];"));
        self.emit(&format!("let {n} = vk_blt[{r} + 1u];"));
        self.bda_used = true;
        let mut q = Ptr::new(PKind::Raw, "", rep_nat(), pointee);
        q.raw = Some(Box::new(RawPtr { var: BDA.to_string(), off: v.clone(), off_c: None, wide: None, ms: None, rm: false, cstride: None, extent: Some((v, n)), guard: None }));
        q
    }

    /// The coordinates of an access to a storage image of a bindless array, as `vec3<i32>`.
    fn bindless_storage_coord(&mut self, id: u32) -> R<String> {
        let code = self.as_kind(id, ScalarKind::Int)?;
        let t = self.type_of(id)?;
        Ok(match self.comp_count(t)? {
            1 => format!("vec3<i32>({code}, 0, 0)"),
            2 => format!("vec3<i32>(({code}).x, ({code}).y, 0)"),
            _ => format!("vec3<i32>(({code}).x, ({code}).y, ({code}).z)"),
        })
    }

    /// An instruction on a storage image or a storage texel buffer of a bindless array.
    fn emit_bindless_storage(&mut self, ins: &Instruction, op: u32, h: &HandleVal) -> R<()> {
        let w = &ins.w;
        let GType::Image(ig) = &h.gt else { return fail("not a storage image") };
        let (scalar, dim, arrayed) = (ig.s.scalar(), ig.dim, ig.arrayed);
        let write = op == Op::ImageWrite;
        let id = if write { 0 } else { w[1] };
        self.uses_bindless_storage = true;
        self.bda_used = true;
        let first = h.handles.first().ok_or_else(|| crate::error::CompileError::internal("an image without a handle"))?;
        let index = h.dyn_.clone().unwrap_or_else(|| "0i".to_string());
        let t = format!("blt{}", self.tr.fresh("i"));
        self.emit(&format!("let {t} = _bl_t({}, u32({index}));", first.tex));
        let bits_of = |code: String| match scalar {
            ScalarKind::Float | ScalarKind::Int => format!("bitcast<vec4<u32>>({code})"),
            _ => code,
        };
        let bits_as = |code: String| match scalar {
            ScalarKind::Float => format!("bitcast<vec4<f32>>({code})"),
            ScalarKind::Int => format!("bitcast<vec4<i32>>({code})"),
            _ => code,
        };
        match op {
            Op::ImageWrite => {
                let c = self.bindless_storage_coord(w[1])?;
                let o = self.img_operands(w, 3)?;
                let sample = match o.sample {
                    Some(n) => self.as_kind(n, ScalarKind::Int)?,
                    None => "0".to_string(),
                };
                let tt = self.type_of(w[2])?;
                let n = self.comp_count(tt)?;
                let texel = self.as_kind(w[2], scalar)?;
                let (ws, z, one) = match scalar {
                    ScalarKind::Float => ("f32", "0.0f", "1.0f"),
                    ScalarKind::Int => ("i32", "0i", "1i"),
                    _ => ("u32", "0u", "1u"),
                };
                let full = match n {
                    1 => format!("vec4<{ws}>({texel}, {z}, {z}, {one})"),
                    2 => format!("vec4<{ws}>({texel}, {z}, {one})"),
                    3 => format!("vec4<{ws}>({texel}, {one})"),
                    _ => texel,
                };
                self.bda_writes = true;
                self.emit(&format!("_bls_store({t}, {c}, {sample}, {});", bits_of(full)));
                Ok(())
            }
            Op::ImageRead => {
                let rt = w[0];
                let c = self.bindless_storage_coord(w[3])?;
                let o = self.img_operands(w, 4)?;
                let sample = match o.sample {
                    Some(n) => self.as_kind(n, ScalarKind::Int)?,
                    None => "0".to_string(),
                };
                let code = bits_as(format!("_bls_load({t}, {c}, {sample})"));
                self.bindless_result(id, rt, code, scalar, 4)
            }
            Op::ImageQuerySize | Op::ImageQuerySizeLod => {
                let rt = w[0];
                let q = format!("vec4<i32>(i32(vk_blt[{t} + 2u]), i32(vk_blt[{t} + 3u]), i32(vk_blt[{t} + 4u]), i32(vk_blt[{t} + 5u]))");
                let (code, n) = match (dim, arrayed) {
                    (SamplerDim::Buffer, _) => (format!("i32(vk_blt[{t} + 5u])"), 1),
                    (SamplerDim::D1, false) => (format!("{q}.x"), 1),
                    (SamplerDim::D1, true) => (format!("{q}.xw"), 2),
                    (SamplerDim::D3, _) => (format!("{q}.xyz"), 3),
                    (_, true) => (format!("{q}.xyw"), 3),
                    _ => (format!("{q}.xy"), 2),
                };
                self.bindless_result(id, rt, code, ScalarKind::Int, n)
            }
            Op::ImageQuerySamples => self.bindless_result(id, w[0], format!("i32(vk_blt[{t} + 9u])"), ScalarKind::Int, 1),
            _ => fail("an image instruction that a bindless array of storage images has no access for"),
        }
    }

    /// The value `code` (`n` components of the kind `from`) as the result `id` of the type `rt`.
    fn bindless_result(&mut self, id: u32, rt: u32, code: String, from: ScalarKind, n: i64) -> R<()> {
        let rt_t = self.t(rt)?;
        let want = self.comp_count(rt)?;
        let mut c = code;
        if !matches!(rt_t, SType::Vector { .. }) && n > 1 {
            c = format!("({c}).x");
        } else if matches!(rt_t, SType::Vector { .. }) && want < n {
            c = format!("({c}).{}", &"xyzw"[..want as usize]);
        }
        let c = self.to_result(&c, from, rt)?;
        self.def(id, rt, &c)
    }

    /// `OpImageTexelPointer` of a storage image of a bindless array: a pointer into the arena, as the atomic instructions take.
    pub(crate) fn bindless_texel_pointer(&mut self, img: &Ptr, id: u32, rt: u32, coord: u32, sample: u32) -> R<()> {
        let first = img.handles.as_ref().and_then(|h| h.first()).ok_or_else(|| crate::error::CompileError::internal("an image without a handle"))?.clone();
        let index = img.dyn_.clone().unwrap_or_else(|| "0i".to_string());
        let c = self.bindless_storage_coord(coord)?;
        let s = self.as_kind(sample, ScalarKind::Int)?;
        let (t, v) = (self.tr.fresh("blp"), self.tr.fresh("bla"));
        self.emit(&format!("let {t} = _bl_t({}, u32({index}));", first.tex));
        self.emit(&format!("let {v} = _bls_word({t}, u32(({c}).x), u32(({c}).y), u32(({c}).z), u32({s})).x * 4u;"));
        self.uses_bindless_storage = true;
        self.bda_used = true;
        self.bda_writes = true;
        let Some(SType::Pointer { pointee, .. }) = self.types.get(&rt).cloned() else { return fail("OpImageTexelPointer without a pointer type") };
        let mut q = Ptr::new(PKind::Raw, "", rep_nat(), pointee);
        q.raw = Some(Box::new(RawPtr { var: BDA.to_string(), off: v, off_c: None, wide: None, ms: None, rm: false, cstride: None, extent: None, guard: None }));
        self.values.insert(id, Val::Ptr(q));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every function a text calls by a name of the library or of a variant is defined in it.
    fn undefined_calls(text: &str) -> Vec<String> {
        let call = regex::Regex::new(r"(^|[^A-Za-z0-9_])(_bl[A-Za-z0-9]*_[A-Za-z0-9_]+)\(").unwrap();
        let mut missing: Vec<String> =
            call.captures_iter(text).map(|c| c[2].to_string()).filter(|n| !text.contains(&format!("fn {n}("))).collect();
        missing.sort();
        missing.dedup();
        missing
    }

    #[test]
    fn lookup_variants_know_the_dimension_and_kind() {
        assert_eq!(lookup_prefix(SamplerDim::D2, SampledKind::Int), "_blv1i_");
        assert_eq!(lookup_prefix(SamplerDim::Cube, SampledKind::Float), "_blv3f_");
        assert_eq!(lookup_prefix(SamplerDim::D1, SampledKind::Uint), "_blv0u_");
        // A module calling no variant gets the library alone.
        assert_eq!(library("let x = _bl_t(_BLK_0_1_T, 0u);"), LIBRARY);
        let lib = library("a = _blv1i_grad(t, s); b = _blv3f_lod(t); c = _blv1i_fetch(t); d = _blv0u_size(t, 0);");
        assert!(undefined_calls(&lib).is_empty(), "{:?}", undefined_calls(&lib));
        // Each variant once, with every lookup of the library.
        for p in ["_blv1i_", "_blv3f_", "_blv0u_"] {
            for f in ["grad", "lod", "qlod", "gather", "fetch", "fetch_buffer", "size", "texel", "at", "level", "lam", "sw", "border"] {
                assert_eq!(lib.matches(&format!("fn {p}{f}(")).count(), 1, "{p}{f}");
            }
        }
        assert!(lib.contains("fn _blv1i_dim(t: u32) -> u32 { return 1u; }"));
        assert!(lib.contains("fn _blv3f_int(t: u32) -> bool { return false; }"));
        assert!(lib.contains("fn _blv0u_int(t: u32) -> bool { return true; }"));
        // The functions that know nothing of the image are the library's, not copied.
        assert!(!lib.contains("fn _blv1i_wrap(") && !lib.contains("fn _blv1i_face("));
        // An integer variant decodes the formats of its kind only; the float one every format (a scaled format is integers read as floats).
        let decode = |p: &str| {
            let a = lib.find(&format!("fn {p}decode(")).unwrap();
            lib[a..a + lib[a..].find("\n}\n").unwrap()].to_string()
        };
        let (i, u, f) = (decode("_blv1i_"), decode("_blv0u_"), decode("_blv3f_"));
        assert!(i.contains("case 13u {") && !i.contains("case 12u {") && !i.contains("case 9u {") && !i.contains("case 43u {"));
        assert!(u.contains("case 12u {") && u.contains("case 3u, 47u {") && !u.contains("case 13u {") && !u.contains("case 42u {"));
        assert!(f.contains("case 9u {") && f.contains("case 43u {") && f.contains("case 12u {"));
        assert_eq!(i.matches('{').count(), i.matches('}').count() + 1);
    }
}
