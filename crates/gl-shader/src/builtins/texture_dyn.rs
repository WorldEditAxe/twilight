//! The hand-made lookups of a dynamically indexed array of samplers, made once. A lookup of an element of such an array is a
//! `switch` over the elements, and the case of an element holds all of the lookup: the hardware sampling, and the one by hand
//! that the sampler's state may ask for instead (`reduced_lookup`). The one by hand is big (loops read the texels of the
//! footprint), the drivers inline it into the shader at each case, and a shader with three lookups of 16 elements took
//! NVIDIA's compiler more than 4 GB. So the cases hold the hardware sampling only, and the one by hand is made once, around
//! the `switch`, by copies of its functions that take the index of the element in place of the texture. What they need of
//! the texture (its size, levels, layers and texels) they ask of small functions of the array, which `switch` over it.
//!
//! What is left in a case is the hardware sampling and the arithmetic around it (the level of detail, the sampler's border
//! and swizzle fixes), which is the same for every element but for the names. A lookup of that shape is made once too, and
//! its `switch`es hold the sampling calls alone (`hoist`): an array of 46 sampled images indexed three times in a loop took
//! NVIDIA's compiler more than 4.5 GB with the arithmetic in each of the 138 cases.
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::LazyLock;

use regex::Regex;

use crate::error::{CompileError, Result};
use crate::translator::util::indent;
use crate::translator::Translator;
use crate::types::{SampledKind, SamplerDim, SamplerType};

use super::texture::Tx;
use super::texture_helpers::manual_sample_helper;

/// The most elements of an array whose sampling calls are all made, the one of the index kept by a `select` (a bigger array
/// has them in the cases of a `switch`). The calls in a `switch` that a loop repeats gave 3D images (and 1D arrays) of an
/// array of four or eight a result of zero in all but some lanes of a quad, on the software back end of the conformance
/// tests; made by every lane, the calls have their derivatives and their lanes whatever the index of each lane is.
const SELECT_LIMIT: usize = 8;

/// A call of a texture function on the texture parameter `t` of a helper.
static RE_TEXTURE_OF_T: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"texture\w*\(t[,)]").unwrap());

/// A temporary of a lookup (the elements' lookups differ in these).
static RE_TEMP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"_wt\d+").unwrap());

/// An argument of a sampling call that WGSL wants as a constant expression (a texel offset).
static RE_OFFSET: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^vec[23]<i32>\(").unwrap());

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Mode {
    /// No element has been seen.
    #[default]
    Undecided,
    /// The lookup by hand is made once, around the `switch`.
    Once,
    /// The lookup by hand stays in the case of each element.
    Inline,
}

/// The lookup by hand of the first element, which the others have the shape of.
struct Site {
    st: SamplerType,
    /// The texture and the sampler's state record of the element it was made for.
    tex: String,
    state: String,
    /// The helper that does the sampling, the lines before the lookup in the case, and the lookup.
    helper: String,
    pre: Vec<String>,
    code: String,
    flags: i32,
}

/// What `emit_dynamic_opaque` collects while it emits the lookups of the elements of an array.
#[derive(Default)]
pub(crate) struct DynManual {
    mode: Mode,
    /// The texture and the sampler's state record of each element, in order.
    texes: Vec<String>,
    states: Vec<String>,
    site: Option<Site>,
}

/// The lines around the `switch` of an array whose lookups by hand are made once.
pub(crate) struct Once {
    /// The index of the element (what the `switch` takes).
    pub index: String,
    /// The lines before the lookup: the index and the state of the element.
    pub head: Vec<String>,
    /// The condition of the lookup by hand, and its lines (they set `tmp`).
    pub cond: String,
    pub manual: Vec<String>,
    /// The prefix of the functions of the array, and the variable that holds the state of the element.
    d: String,
    state: String,
}

impl DynManual {
    pub(crate) fn is_once(&self) -> bool {
        self.mode == Mode::Once
    }
}

/// The text of `s` as the lookup of the element `ti` of the array `d`, whose sampler state is `ds`: `None` when it still
/// names the texture.
fn render(s: &str, site: &Site, d: &str, ti: &str, ds: &str) -> Option<String> {
    let tex = &site.tex;
    let f = &site.helper;
    let out = s
        .replace(&site.state, ds)
        .replace(&format!("textureDimensions({tex}, "), &format!("{d}_dim({ti}, "))
        .replace(&format!("textureDimensions({tex})"), &format!("{d}_dim({ti}, 0i)"))
        .replace(&format!("textureNumLevels({tex})"), &format!("{d}_lv({ti})"))
        .replace(&format!("textureNumLayers({tex})"), &format!("{d}_ly({ti})"))
        .replace(&format!("textureLoad({tex}, "), &format!("{d}_ld({ti}, "))
        .replace(&format!("{f}({tex}, "), &format!("{f}{d}({ti}, "));
    (!out.contains(tex.as_str())).then_some(out)
}

/// The copies of the functions of the sampling helper `f` that take the index of an element of the array `d` as `t`.
fn index_helpers(tr: &Translator, st: &SamplerType, f: &str, d: &str) -> Option<Vec<(String, String)>> {
    let tex_t = tr.handle_type(st).ok()?;
    let mut out = Vec::new();
    for suffix in ["", "_l", "_t"] {
        let text = tr.helper_defs.get(&format!("{f}{suffix}"))?;
        let at = text.find("(t: ")? + 4;
        if !text[at..].starts_with(&tex_t) {
            return None;
        }
        let text = format!("{}i32{}", &text[..at], &text[at + tex_t.len()..])
            .replace(f, &format!("{f}{d}"))
            .replace("textureDimensions(t, ", &format!("{d}_dim(t, "))
            .replace("textureNumLevels(t)", &format!("{d}_lv(t)"))
            .replace("textureNumLayers(t)", &format!("{d}_ly(t)"))
            .replace("textureLoad(t, ", &format!("{d}_ld(t, "));
        if RE_TEXTURE_OF_T.is_match(&text) {
            return None;
        }
        out.push((format!("{f}{d}{suffix}"), text));
    }
    Some(out)
}

/// The functions of the array `d` that ask the element `i` for what a lookup by hand needs of it.
fn dispatchers(st: &SamplerType, d: &str, texes: &[String], states: &[String]) -> Vec<(String, String)> {
    let n = if st.dim == SamplerDim::D3 { 3 } else { 2 };
    let one = |name: &str, params: &str, ret: &str, arm: &dyn Fn(usize) -> String| {
        let last = texes.len().saturating_sub(1);
        let arms: String = (0..texes.len())
            .map(|k| format!("    {}: {{ r = {}; }}\n", if k == last { "default".to_string() } else { format!("case {k}i") }, arm(k)))
            .collect();
        (name.to_string(), format!("fn {name}({params}) -> {ret} {{\n  var r: {ret};\n  switch (i) {{\n{arms}  }}\n  return r;\n}}"))
    };
    let mut out = vec![
        one(&format!("{d}_dim"), "i: i32, l: i32", &format!("vec{n}<u32>"), &|k| format!("textureDimensions({}, l)", texes[k])),
        one(&format!("{d}_lv"), "i: i32", "u32", &|k| format!("textureNumLevels({})", texes[k])),
    ];
    if st.arrayed {
        out.push(one(&format!("{d}_ly"), "i: i32", "u32", &|k| format!("textureNumLayers({})", texes[k])));
        out.push(one(&format!("{d}_ld"), &format!("i: i32, w: vec2<i32>, a: i32, l: i32"), "vec4<f32>", &|k| format!("textureLoad({}, w, a, l)", texes[k])));
    } else {
        out.push(one(&format!("{d}_ld"), &format!("i: i32, w: vec{n}<i32>, l: i32"), "vec4<f32>", &|k| format!("textureLoad({}, w, l)", texes[k])));
    }
    out.push(one(&format!("{d}_st"), "i: i32", "_WSmpState", &|k| states[k].clone()));
    out
}

/// A call of a sampling function of an element of the array that a line holds.
struct Call {
    func: String,
    smp: String,
    /// The arguments after the texture and the sampler.
    args: Vec<String>,
    /// Where the call is in the line.
    span: std::ops::Range<usize>,
}

/// The length of what is in front of the bracket that closes the one `s` follows (`None` when it does not close).
fn close_of(s: &str) -> Option<usize> {
    let mut depth = 1usize;
    for (i, c) in s.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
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

/// The arguments of a call: `s` cut at the commas that are not inside brackets.
fn split_args(s: &str) -> Vec<&str> {
    let (mut parts, mut depth, mut from) = (Vec::new(), 0usize, 0);
    for (i, c) in s.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                parts.push(s[from..i].trim());
                from = i + 1;
            }
            _ => {}
        }
    }
    parts.push(s[from..].trim());
    parts
}

/// The calls of the sampling functions on the texture `tex` in `line`: `None` when it holds a call of another shape.
fn calls_of(line: &str, tex: &str) -> Option<Vec<Call>> {
    let mut out: Vec<Call> = Vec::new();
    let mut from = 0;
    while let Some(at) = line[from..].find("textureSample") {
        let start = from + at;
        let open = start + line[start..].find('(')?;
        let func = &line[start..open];
        if !matches!(func, "textureSample" | "textureSampleLevel" | "textureSampleGrad" | "textureSampleBias") {
            return None;
        }
        let end = open + 1 + close_of(&line[open + 1..])?;
        let inner = &line[open + 1..end];
        let parts = split_args(inner);
        // (A call inside the arguments of another is not one of this shape.)
        if parts.len() < 3 || parts[0] != tex || parts[2..].iter().any(|a| a.contains("textureSample")) {
            return None;
        }
        out.push(Call { func: func.to_string(), smp: parts[1].to_string(), args: parts[2..].iter().map(|a| a.to_string()).collect(), span: start..end + 1 });
        from = end + 1;
    }
    Some(out)
}

/// The three parts of `if (cond) { then } else { els }` on one line, as ranges of it.
fn split_if(line: &str) -> Option<[std::ops::Range<usize>; 3]> {
    let cond_end = 4 + close_of(line.strip_prefix("if (")?)?;
    if !line[cond_end + 1..].starts_with(" { ") {
        return None;
    }
    let then_start = cond_end + 4;
    // (The space before the brace that closes the branch is not the branch's.)
    let then_end = then_start + close_of(&line[then_start..])? - 1;
    let els_start = then_end + " } else { ".len();
    if !line[then_end..].starts_with(" } else { ") || !line.ends_with(" }") || els_start > line.len() - 2 {
        return None;
    }
    Some([4..cond_end, then_start..then_end, els_start..line.len() - 2])
}

/// `line` with the names of the element (its texture, sampler and state) and the temporaries taken out.
fn shape(line: &str, tex: &str, smp: Option<&str>, state: &str) -> String {
    let mut out = RE_TEMP.replace_all(line, "_wt").replace(tex, "TEX").replace(state, "STATE");
    if let Some(smp) = smp.filter(|s| !s.is_empty()) {
        out = out.replace(smp, "SMP");
    }
    out
}

impl Tx<'_> {
    /// Whether the lookup by hand of this element is made once, around the `switch` of the array it is an element of. `prefix`
    /// are the lines the case holds before the lookup, `pre` the lines of the lookup and `code` its value. (A lookup of an
    /// element that is not made once stays in the case, and is made there.)
    pub(super) fn defer_manual(&mut self, tr: &mut Translator, prefix: &[String], pre: &[String], code: &str, flags: i32) -> Result<bool> {
        let Some(mut dm) = tr.dyn_manual.take() else { return Ok(false) };
        let r = self.offer_manual(tr, &mut dm, prefix, pre, code, flags);
        tr.dyn_manual = Some(dm);
        r
    }

    fn offer_manual(&mut self, tr: &mut Translator, dm: &mut DynManual, prefix: &[String], pre: &[String], code: &str, flags: i32) -> Result<bool> {
        let state = self.state_or_default(tr);
        match dm.mode {
            Mode::Inline => return Ok(false),
            Mode::Once => {
                dm.texes.push(self.tex.clone());
                dm.states.push(state);
                return Ok(true);
            }
            Mode::Undecided => {}
        }
        let st = self.st;
        let plain = !st.shadow && !st.ms && st.s == SampledKind::Float && matches!(st.dim, SamplerDim::D2 | SamplerDim::D3);
        // (The flags are tested on the state of the element: the lookup says it takes the same record.)
        if !plain || self.smp_state.as_deref() != Some(state.as_str()) {
            dm.mode = Mode::Inline;
            return Ok(false);
        }
        let helper = manual_sample_helper(tr, &st)?;
        let site = Site { st, tex: self.tex.clone(), state: state.clone(), helper, pre: prefix.iter().chain(pre).cloned().collect(), code: code.to_string(), flags };
        // (Does it come out in terms of the index? The names are those of the real one, which is made at the end.)
        let fits = site.pre.iter().chain(std::iter::once(&site.code)).all(|l| render(l, &site, "_wdx", "ti", "ds").is_some())
            && index_helpers(tr, &st, &site.helper, "_wdx").is_some();
        if !fits {
            dm.mode = Mode::Inline;
            return Ok(false);
        }
        dm.mode = Mode::Once;
        dm.texes.push(self.tex.clone());
        dm.states.push(state);
        dm.site = Some(site);
        Ok(true)
    }
}

impl DynManual {
    /// The lines of the lookup by hand of an array of `count` elements, once all of the elements are emitted: the functions
    /// it needs are defined; `idx` is the code of the index and `tmp` the variable the lookup sets.
    pub(crate) fn finish(&self, tr: &mut Translator, count: usize, idx: &str, tmp: &str) -> Result<Once> {
        let site = self.site.as_ref().filter(|_| self.texes.len() == count && self.states.len() == count);
        let Some(site) = site else {
            return Err(CompileError::internal("a dynamically indexed sampler array: the lookups of its elements differ"));
        };
        let mut h = DefaultHasher::new();
        (site.st, &self.texes, &self.states).hash(&mut h);
        let d = format!("_wd{:08x}", h.finish() as u32);
        for (name, text) in dispatchers(&site.st, &d, &self.texes, &self.states) {
            tr.helper(&name, &text);
        }
        let Some(helpers) = index_helpers(tr, &site.st, &site.helper, &d) else {
            return Err(CompileError::internal("a dynamically indexed sampler array: the sampling helper takes no index"));
        };
        for (name, text) in helpers {
            tr.helper(&name, &text);
        }
        let (ti, ds) = (tr.fresh("t"), tr.fresh("t"));
        let made = |s: &str| render(s, site, &d, &ti, &ds);
        let bad = || CompileError::internal("a dynamically indexed sampler array: a lookup by hand names the texture");
        let mut manual = Vec::with_capacity(site.pre.len() + 1);
        for l in &site.pre {
            manual.push(indent(&made(l).ok_or_else(bad)?));
        }
        manual.push(indent(&format!("{tmp} = {};", made(&site.code).ok_or_else(bad)?)));
        Ok(Once {
            head: vec![format!("let {ti} = i32({idx});"), format!("let {ds} = {d}_st({ti});")],
            cond: format!("({ds}.p.y & {}) != 0", site.flags),
            index: ti,
            manual,
            d,
            state: ds,
        })
    }

    /// The lines of the lookups of the elements (`arms`, the lines of the case of each) as one, with the `switch`es over the
    /// elements around the sampling calls alone: `None` when the elements' lines differ by more than their names, or hold
    /// something a function of the array cannot stand for (the lines then stay in the cases).
    pub(crate) fn hoist(&self, tr: &mut Translator, once: &Once, arms: &[Vec<String>]) -> Option<Vec<String>> {
        let site = self.site.as_ref()?;
        let n = arms.len();
        if n == 0 || self.texes.len() != n || self.states.len() != n {
            return None;
        }
        let calls: Vec<Vec<Vec<Call>>> = (0..n).map(|k| arms[k].iter().map(|l| calls_of(l, &self.texes[k])).collect::<Option<Vec<_>>>()).collect::<Option<_>>()?;
        if calls[0].iter().all(Vec::is_empty) {
            return None;
        }
        let shapes: Vec<Vec<String>> = (0..n)
            .map(|k| {
                let smp = calls[k].iter().flatten().next().map(|c| c.smp.as_str());
                arms[k].iter().map(|l| shape(l, &self.texes[k], smp, &self.states[k])).collect()
            })
            .collect();
        if shapes.iter().any(|s| *s != shapes[0]) {
            return None;
        }
        let (d, ti, ds) = (&once.d, &once.index, &once.state);
        let text = |s: &str| render(s, site, d, ti, ds);
        // The variable and the lines of the `switch` over the elements for the call `c` of the line `j`.
        let sampled = |tr: &mut Translator, j: usize, c: usize, bound: &[String]| -> (String, Vec<String>) {
            let var = tr.fresh("t");
            let mut sw = vec![format!("var {var}: vec4<f32>;")];
            if n <= SELECT_LIMIT {
                let mut value = format!("{var}_{}", n - 1);
                for k in 0..n {
                    let call = &calls[k][j][c];
                    sw.push(format!("let {var}_{k} = {}({}, {}, {});", call.func, self.texes[k], call.smp, bound.join(", ")));
                    if k + 1 < n {
                        value = format!("select({value}, {var}_{k}, {ti} == {k}i)");
                    }
                }
                sw.push(format!("{var} = {value};"));
                return (var, sw);
            }
            sw.push(format!("switch ({ti}) {{"));
            for k in 0..n {
                let call = &calls[k][j][c];
                let label = if k == n - 1 { "default".to_string() } else { format!("case {k}i") };
                sw.push(format!("  {label}: {{ {var} = {}({}, {}, {}); }}", call.func, self.texes[k], call.smp, bound.join(", ")));
            }
            sw.push("}".to_string());
            (var, sw)
        };
        // A range of the line `j` with its calls made before it.
        let part = |tr: &mut Translator, j: usize, line: &str, range: std::ops::Range<usize>| -> Option<(Vec<String>, String)> {
            let mut hoisted: Vec<String> = Vec::new();
            let mut out = String::new();
            let mut at = range.start;
            for (c, call) in calls[0][j].iter().enumerate().filter(|(_, c)| c.span.start >= range.start && c.span.end <= range.end) {
                let mut bound = Vec::with_capacity(call.args.len());
                for a in &call.args {
                    let a = text(a)?;
                    if RE_OFFSET.is_match(&a) {
                        bound.push(a);
                    } else {
                        let v = tr.fresh("t");
                        hoisted.push(format!("let {v} = {a};"));
                        bound.push(v);
                    }
                }
                let (var, sw) = sampled(tr, j, c, &bound);
                hoisted.extend(sw);
                out.push_str(&line[at..call.span.start]);
                out.push_str(&var);
                at = call.span.end;
            }
            out.push_str(&line[at..range.end]);
            Some((hoisted, text(&out)?))
        };
        let mut out: Vec<String> = Vec::new();
        for (j, line) in arms[0].iter().enumerate() {
            let cs = &calls[0][j];
            if line.starts_with("if (") {
                let [cond, then, els] = split_if(line)?;
                // (A call outside the branches would be made unconditionally; none is made so.)
                if cs.iter().any(|c| c.span.start < then.start) {
                    return None;
                }
                let (th, tt) = part(tr, j, line, then)?;
                let (eh, et) = part(tr, j, line, els)?;
                out.push(format!("if ({}) {{", text(&line[cond])?));
                out.extend(th.iter().chain(std::iter::once(&tt)).map(|l| indent(l)));
                out.push("} else {".to_string());
                out.extend(eh.iter().chain(std::iter::once(&et)).map(|l| indent(l)));
                out.push("}".to_string());
            } else if cs.is_empty() {
                out.push(text(line)?);
            } else if line.contains(['{', '}']) {
                return None;
            } else {
                let (h, t) = part(tr, j, line, 0..line.len())?;
                out.extend(h);
                out.push(t);
            }
        }
        // What the array says of an element that does not depend on the lookup is asked once.
        let mut head: Vec<String> = Vec::new();
        for query in [format!("{d}_dim({ti}, 0i)"), format!("{d}_lv({ti})"), format!("{d}_ly({ti})")] {
            if out.iter().map(|l| l.matches(query.as_str()).count()).sum::<usize>() > 1 {
                let v = tr.fresh("t");
                out.iter_mut().for_each(|l| *l = l.replace(query.as_str(), &v));
                head.push(format!("let {v} = {query};"));
            }
        }
        head.extend(out);
        Some(head)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sampling_calls_of_a_line_are_found_with_their_arguments() {
        let line = "if (c.z > 0.0f) { r = mix(f(textureSampleLevel(a_t, a_s, uv, c.x), vec2<f32>(1.0f, 2.0f)), textureSampleGrad(a_t, a_s, uv, dx, dy), c.z); } else { r = o; }";
        let calls = calls_of(line, "a_t").unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!((calls[0].func.as_str(), calls[0].smp.as_str(), calls[0].args.as_slice()), ("textureSampleLevel", "a_s", &["uv".to_string(), "c.x".to_string()][..]));
        assert_eq!(&line[calls[1].span.clone()], "textureSampleGrad(a_t, a_s, uv, dx, dy)");
        // A call on another texture, or one inside another, is not of the shape.
        assert!(calls_of(line, "b_t").is_none());
        assert!(calls_of("x = textureSample(a_t, a_s, textureSampleLevel(a_t, a_s, uv, 0.0f));", "a_t").is_none());
        assert!(calls_of("x = textureSampleCompare(a_t, a_s, uv, 0.5f);", "a_t").is_none());
        assert!(calls_of("let x = 1.0f;", "a_t").unwrap().is_empty());
    }

    #[test]
    fn a_branch_on_one_line_is_cut_into_its_condition_and_branches() {
        let line = "if (a && (b & 7) != 0) { r = mix(x, y, z); } else { r = o; }";
        let [c, t, e] = split_if(line).unwrap();
        assert_eq!((&line[c], &line[t], &line[e]), ("a && (b & 7) != 0", "r = mix(x, y, z);", "r = o;"));
        assert!(split_if("if (a) { r = 1; }").is_none());
        assert!(split_if("let x = 1;").is_none());
    }

    #[test]
    fn the_lines_of_two_elements_have_one_shape() {
        let a = shape("let _wt3 = f(tex_0_t, vk_state.smp[0u].p.y); x = textureSampleGrad(tex_0_t, tex_0_s, _wt3);", "tex_0_t", Some("tex_0_s"), "vk_state.smp[0u]");
        let b = shape("let _wt19 = f(tex_1_t, vk_state.smp[1u].p.y); x = textureSampleGrad(tex_1_t, tex_1_s, _wt19);", "tex_1_t", Some("tex_1_s"), "vk_state.smp[1u]");
        assert_eq!(a, b);
    }
}
