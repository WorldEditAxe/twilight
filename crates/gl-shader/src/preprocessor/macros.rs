//! Preprocessor extension macro lists, token streams, macro and conditional records, small token helpers.
//! Ports `src/glsl/preprocessor/macros.ts`.
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::LazyLock;

use regex::Regex;

use super::lexer::{mk_tok, would_merge, HideSet, Kind, Line, Tok};
use crate::jsnum;

/// Separator whitespace token.
pub fn sep_ws(line: i64) -> Tok {
    mk_tok(Kind::Ws, " ", line)
}

/// Extension macros of desktop GLSL only (removed for ESSL sources).
pub static DESKTOP_EXTENSION_MACROS: [&str; 3] =
    ["GL_ARB_gpu_shader_fp64", "GL_ARB_vertex_attrib_64bit", "GL_ARB_texture_rectangle"];

/// Desktop GLSL extensions a GL 4.6 context supports by default (the context passes its list as GL_*
/// defines): `#extension <other> : require` is an error, `enable` / `warn` a warning. Same order as the TS list.
pub static GLSL_EXTENSION_MACROS: &[&str] = &[
    "GL_ARB_arrays_of_arrays", "GL_ARB_blend_func_extended", "GL_ARB_compute_shader", "GL_ARB_draw_buffers",
    "GL_ARB_draw_instanced", "GL_ARB_conservative_depth", "GL_ARB_cull_distance", "GL_ARB_enhanced_layouts",
    "GL_ARB_explicit_attrib_location",
    "GL_ARB_explicit_uniform_location", "GL_ARB_fragment_coord_conventions", "GL_ARB_fragment_layer_viewport",
    "GL_ARB_gpu_shader5", "GL_ARB_sample_shading",
    "GL_ARB_separate_shader_objects", "GL_ARB_shader_atomic_counters", "GL_ARB_shader_bit_encoding",
    "GL_ARB_shader_draw_parameters",
    "GL_ARB_shader_image_load_store", "GL_ARB_shader_image_size", "GL_ARB_shader_storage_buffer_object",
    "GL_ARB_shader_subroutine",
    "GL_ARB_shader_texture_image_samples", "GL_ARB_shading_language_420pack", "GL_ARB_tessellation_shader",
    "GL_ARB_texture_cube_map_array",
    "GL_ARB_texture_gather", "GL_ARB_texture_multisample", "GL_ARB_texture_query_levels",
    "GL_ARB_texture_query_lod", "GL_ARB_texture_rectangle", "GL_ARB_uniform_buffer_object",
    "GL_ARB_viewport_array",
    "GL_ARB_sparse_texture2", "GL_ARB_sparse_texture_clamp", "GL_EXT_fragment_shading_rate",
    "GL_KHR_blend_equation_advanced",
    "GL_OVR_multiview", "GL_OVR_multiview2", "GL_EXT_texture_shadow_lod", "GL_EXT_texture_array",
    "GL_EXT_shader_integer_mix",
    "GL_ARB_shader_viewport_layer_array", "GL_AMD_vertex_shader_layer", "GL_AMD_vertex_shader_viewport_index",
    "GL_NV_viewport_array2",
    "GL_ARB_post_depth_coverage",
    "GL_EXT_shader_framebuffer_fetch", "GL_EXT_shader_framebuffer_fetch_non_coherent",
    "GL_ARM_shader_framebuffer_fetch_depth_stencil",
    "GL_ARB_fragment_shader_interlock", "GL_NV_fragment_shader_interlock",
    "GL_INTEL_fragment_shader_ordering",
    "GL_INTEL_conservative_rasterization", "GL_ARB_bindless_texture",
    // gl_FragStencilRefARB / gl_FragStencilRefAMD (emulated with one pass per stencil bit, see drawStencilExport).
    "GL_ARB_shader_stencil_export", "GL_AMD_shader_stencil_export",
    // Legacy names of GLSL functionality the translator has in every version.
    "GL_ARB_shader_precision", "GL_ARB_shading_language_packing", "GL_ARB_shader_atomic_counter_ops",
    "GL_ARB_shader_group_vote",
    "GL_ARB_derivative_control", "GL_ARB_shader_texture_lod", "GL_ARB_ES3_1_compatibility",
    "GL_EXT_gpu_shader4", "GL_ARB_geometry_shader4",
    // Shader language extensions (emulated, see int64.ts).
    "GL_ARB_gpu_shader_int64", "GL_AMD_gpu_shader_int64", "GL_NV_bindless_texture", "GL_AMD_shader_trinary_minmax", "GL_MESA_shader_integer_functions",
    "GL_INTEL_shader_integer_functions2", "GL_NV_shader_atomic_int64", "GL_NV_shader_atomic_float",
    "GL_INTEL_shader_atomic_float_minmax",
    "GL_AMD_conservative_depth", "GL_ARB_shading_language_include", "GL_ARB_shader_clock",
    "GL_EXT_shader_clock", "GL_EXT_shader_realtime_clock", "GL_AMD_texture_texture4",
    "GL_EXT_shader_image_load_store",
    "GL_EXT_demote_to_helper_invocation", "GL_NV_compute_shader_derivatives",
    "GL_EXT_shader_samples_identical",
    "GL_ARB_compute_variable_group_size", "GL_EXT_shader_image_load_formatted",
];

/// Supplies following code lines to a multi-line macro invocation.
pub struct LineSource<'a> {
    pub last: usize,
    lines: &'a [Line],
}

impl<'a> LineSource<'a> {
    pub fn new(lines: &'a [Line], idx: usize) -> Self {
        LineSource { last: idx, lines }
    }

    /// Next code line's tokens (preceded by a separator), or None.
    pub fn pull_line(&mut self) -> Option<Vec<Tok>> {
        let j = self.last + 1;
        if j >= self.lines.len() || self.lines[j].directive {
            return None;
        }
        self.last = j;
        let toks = &self.lines[j].toks;
        let mut out = vec![sep_ws(toks.first().map_or(0, |t| t.line))];
        out.extend(toks.iter().cloned());
        Some(out)
    }

    /// If the next non-blank line is a code line starting with '(', returns the tokens of all lines up to and
    /// including it; otherwise None.
    pub fn pull_to_paren(&mut self) -> Option<Vec<Tok>> {
        for j in self.last + 1..self.lines.len() {
            let l = &self.lines[j];
            if l.directive {
                return None;
            }
            let Some(f) = l.toks.iter().find(|t| t.kind != Kind::Ws) else { continue };
            if !f.is_punct("(") {
                return None;
            }
            let fline = f.line;
            let mut out = Vec::new();
            for k in self.last + 1..=j {
                out.push(sep_ws(fline));
                out.extend(self.lines[k].toks.iter().cloned());
            }
            self.last = j;
            return Some(out);
        }
        None
    }
}

pub struct Stream<'a> {
    stack: Vec<Tok>,
    pub src: Option<LineSource<'a>>,
}

impl<'a> Stream<'a> {
    pub fn new(toks: &[Tok], src: Option<LineSource<'a>>) -> Self {
        Stream { stack: toks.iter().rev().cloned().collect(), src }
    }
    pub fn next(&mut self) -> Option<Tok> {
        self.stack.pop()
    }
    /// Next token, pulling further source lines when the stream is exhausted.
    pub fn next_pull(&mut self) -> Option<Tok> {
        if self.stack.is_empty() {
            if let Some(src) = self.src.as_mut() {
                if let Some(more) = src.pull_line() {
                    self.push_front(&more);
                }
            }
        }
        self.stack.pop()
    }
    pub fn push_front(&mut self, toks: &[Tok]) {
        for t in toks.iter().rev() {
            self.stack.push(t.clone());
        }
    }
}

pub struct Macro {
    pub params: Option<Vec<String>>,
    pub body: Vec<Tok>,
    pub builtin: bool,
}

pub struct Cond {
    pub parent_active: bool,
    pub taken: bool,
    pub active: bool,
    pub saw_else: bool,
    pub line: i64,
    pub directive: String,
}

/// Binary operator precedence (`BIN_PREC`).
pub fn bin_prec(op: &str) -> Option<u8> {
    Some(match op {
        "||" => 1,
        "&&" => 2,
        "|" => 3,
        "^" => 4,
        "&" => 5,
        "==" | "!=" => 6,
        "<" | ">" | "<=" | ">=" => 7,
        "<<" | ">>" => 8,
        "+" | "-" => 9,
        "*" | "/" | "%" => 10,
        _ => return None,
    })
}

pub fn is_dynamic_macro(name: &str) -> bool {
    matches!(name, "__LINE__" | "__FILE__" | "__VERSION__")
}

pub fn trim_ws(toks: &[Tok]) -> &[Tok] {
    let mut a = 0;
    let mut b = toks.len();
    while a < b && toks[a].kind == Kind::Ws {
        a += 1;
    }
    while b > a && toks[b - 1].kind == Kind::Ws {
        b -= 1;
    }
    &toks[a..b]
}

pub fn union(a: &Option<HideSet>, b: &HideSet) -> HideSet {
    match a {
        Some(a) if !a.is_empty() => {
            let mut r: HashSet<String> = (**a).clone();
            for x in b.iter() {
                r.insert(x.clone());
            }
            Rc::new(r)
        }
        _ => b.clone(),
    }
}

/// The digits of an integer literal, `^(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)[uU]?$` (no digit of the three forms is a
/// `u`, so the suffix is the last character when it is one).
fn int_literal_body(text: &str) -> Option<&str> {
    let body = text.strip_suffix(['u', 'U']).unwrap_or(text);
    let ok = match body.as_bytes() {
        [b'0', b'x' | b'X', digits @ ..] => !digits.is_empty() && digits.iter().all(u8::is_ascii_hexdigit),
        [b'0', digits @ ..] => digits.iter().all(|c| (b'0'..=b'7').contains(c)),
        [b'1'..=b'9', digits @ ..] => digits.iter().all(u8::is_ascii_digit),
        _ => false,
    };
    ok.then_some(body)
}

/// `parseIntLiteral`: the literal's value as an int32 (`| 0`), or None.
pub fn parse_int_literal(text: &str) -> Option<i32> {
    let body = int_literal_body(text)?;
    let v = if body.starts_with("0x") || body.starts_with("0X") {
        jsnum::parse_int(&body[2..], 16)
    } else if body.len() > 1 && body.starts_with('0') {
        jsnum::parse_int(body, 8)
    } else {
        jsnum::parse_int(body, 10)
    };
    Some(jsnum::to_int32(v))
}

/// Trims a macro body and collapses whitespace runs into single spaces.
pub fn normalize_body(toks: &[Tok]) -> Vec<Tok> {
    let mut out: Vec<Tok> = Vec::new();
    for t in trim_ws(toks) {
        if t.kind == Kind::Ws {
            if out.last().is_some_and(|l| l.kind == Kind::Ws) {
                continue;
            }
            out.push(mk_tok(Kind::Ws, " ", t.line));
        } else {
            let mut c = t.clone();
            c.nl = 0;
            out.push(c);
        }
    }
    out
}

pub fn same_macro(m: &Macro, params: &Option<Vec<String>>, body: &[Tok]) -> bool {
    if m.params.is_some() != params.is_some() {
        return false;
    }
    if let (Some(a), Some(b)) = (&m.params, params) {
        if a.join(",") != b.join(",") {
            return false;
        }
    }
    if m.body.len() != body.len() {
        return false;
    }
    m.body.iter().zip(body).all(|(a, b)| a.kind == b.kind && a.text == b.text)
}

static MULTI_SPACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r" +").unwrap());

pub fn tok_text(toks: &[Tok]) -> String {
    let s: String = trim_ws(toks).iter().map(|t| if t.kind == Kind::Ws { " " } else { t.text.as_str() }).collect();
    MULTI_SPACE.replace_all(&s, " ").into_owned()
}

/// Emits tokens, keeping original spacing and separating tokens that would merge.
pub fn emit(toks: &[Tok]) -> String {
    let mut out = String::new();
    let mut prev: Option<&Tok> = None;
    for t in toks {
        if t.kind == Kind::Ws {
            out.push_str(&t.text);
            for _ in 0..t.nl {
                out.push('\n');
            }
            prev = None;
            continue;
        }
        // Adjacent source tokens never merge (they were lexed maximally), but tokens brought together by an
        // (empty) expansion might.
        if let Some(p) = prev {
            if would_merge(&p.text, &t.text) {
                out.push(' ');
            }
        }
        out.push_str(&t.text);
        prev = Some(t);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int_literal_body_is_the_pattern() {
        let re = Regex::new(r"^(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)[uU]?$").unwrap();
        let alphabet: Vec<char> = "0x7a9uUX8F-é".chars().collect();
        let mut texts: Vec<String> = vec![String::new()];
        let mut level = vec![String::new()];
        for _ in 0..5 {
            level = level.iter().flat_map(|p| alphabet.iter().map(move |c| format!("{p}{c}"))).collect();
            texts.extend(level.iter().cloned());
        }
        for t in &texts {
            let want = re.captures(t).map(|m| m.get(1).unwrap().as_str().to_string());
            assert_eq!(int_literal_body(t).map(str::to_string), want, "{t:?}");
        }
    }
}
