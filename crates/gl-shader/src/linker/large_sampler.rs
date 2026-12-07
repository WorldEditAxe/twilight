//! Samplers of textures larger than the device's (`gpu::TexturePiece`): the texture is several textures, each bound to the stage (`<tex>_lp<k>`, a 2D array of
//! the piece's layers and levels), and every lookup of the sampler's texture variable becomes a lookup by hand that reads the texels of the piece that holds
//! them: loads, sizes, filtered lookups (the filter, the level of detail, the wrap modes, the border color and the reduction of the sampler's state record),
//! depth comparisons and gathers. Filtering across the edges of the pieces takes the texels on both sides, as one texture does.

use super::types::{LargePiece, LargeSampler};
use crate::error::Result;

/// The bound type of the pieces of a sampler: `kind` "f", "i", "u" or "d" (depth).
pub fn piece_type(kind: char) -> &'static str {
    match kind {
        'i' => "texture_2d_array<i32>",
        'u' => "texture_2d_array<u32>",
        'd' => "texture_depth_2d_array",
        _ => "texture_2d_array<f32>",
    }
}

/// The arguments of the calls of `name` in `code` whose argument `at` is `var`: (start of the call, end, arguments).
fn calls(code: &str, name: &str, var: &str, at: usize) -> Vec<(usize, usize, Vec<String>)> {
    let mut out = Vec::new();
    let pat = format!("{name}(");
    let bytes = code.as_bytes();
    let mut from = 0;
    while let Some(k) = code[from..].find(&pat) {
        let start = from + k;
        from = start + pat.len();
        if start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_') {
            continue;
        }
        let mut depth = 0i32;
        let mut args = Vec::new();
        let mut arg_start = from;
        let mut end = None;
        for (j, ch) in code[from..].char_indices() {
            match ch {
                '(' | '[' => depth += 1,
                ')' | ']' if depth > 0 => depth -= 1,
                ')' => {
                    args.push(code[arg_start..from + j].trim().to_string());
                    end = Some(from + j + 1);
                    break;
                }
                ',' if depth == 0 => {
                    args.push(code[arg_start..from + j].trim().to_string());
                    arg_start = from + j + 1;
                }
                _ => {}
            }
        }
        if let Some(end) = end {
            if args.get(at).is_some_and(|a| a == var) {
                out.push((start, end, args));
            }
        }
    }
    out
}

/// `code` with the lookups of the texture variable `var` of the sampler `ls` made by hand, and the helpers they call.
pub fn rewrite(code: &str, var: &str, ls: &LargeSampler, kind: char, arrayed: bool, fragment: bool, cube: bool) -> Result<String> {
    let mut code = code.to_string();
    if cube {
        return Ok(rewrite_cube(&code, var, ls, kind, fragment));
    }
    let n = |s: &str| format!("_wl{s}_{var}");
    // textureGather(component, t, s, ...) has the texture second.
    let names: [(&str, usize); 14] = [
        ("textureSampleCompareLevel", 0),
        ("textureSampleCompare", 0),
        ("textureSampleBaseClampToEdge", 0),
        ("textureSampleLevel", 0),
        ("textureSampleBias", 0),
        ("textureSampleGrad", 0),
        ("textureSample", 0),
        ("textureGatherCompare", 0),
        ("textureGather", 1),
        ("textureGather", 0),
        ("textureLoad", 0),
        ("textureDimensions", 0),
        ("textureNumLevels", 0),
        ("textureNumLayers", 0),
    ];
    for (name, at) in names {
        loop {
            let found = calls(&code, name, var, at);
            let Some((s, e, args)) = found.into_iter().next() else { break };
            let a = |k: usize| args.get(k).cloned().unwrap_or_default();
            // (Array lookups name the layer after the coordinates.)
            let (layer, rest): (String, Vec<String>) = if arrayed && name != "textureDimensions" && name != "textureNumLevels" && name != "textureNumLayers" {
                let first = if name == "textureLoad" { 2 } else if name == "textureGather" && at == 1 { 4 } else { 3 };
                (format!("i32({})", a(first)), args.iter().skip(first + 1).cloned().collect())
            } else {
                let first = if name == "textureLoad" { 2 } else if name == "textureGather" && at == 1 { 4 } else { 3 };
                ("0i".to_string(), args.iter().skip(first).cloned().collect())
            };
            let off = |k: usize| rest.get(k).cloned().unwrap_or_else(|| "vec2<i32>(0i)".to_string());
            let rep = match (name, at) {
                ("textureLoad", _) => format!("{}(vec2<i32>({}), {layer}, i32({}))", n("t"), a(1), rest.first().cloned().unwrap_or_else(|| "0i".to_string())),
                ("textureDimensions", _) => format!("{}(i32({}))", n("d"), args.get(1).cloned().unwrap_or_else(|| "0i".to_string())),
                ("textureNumLevels", _) => format!("{}u", ls.levels),
                ("textureNumLayers", _) => format!("{}u", ls.layers),
                ("textureSample", _) => format!("{}({}, {layer}, {}(vec2<f32>({})), {})", n("s"), a(2), n("lod"), a(2), off(0)),
                ("textureSampleBias", _) => format!("{}({}, {layer}, {}(vec2<f32>({})) + {}, {})", n("s"), a(2), n("lod"), a(2), rest[0], off(1)),
                ("textureSampleLevel", _) => format!("{}({}, {layer}, f32({}), {})", n("s"), a(2), rest[0], off(1)),
                ("textureSampleBaseClampToEdge", _) => format!("{}({}, 0i, 0.0f, vec2<i32>(0i))", n("s"), a(2)),
                ("textureSampleGrad", _) => format!("{}({}, {layer}, {}({}, {}), {})", n("s"), a(2), n("lodg"), rest[0], rest[1], off(2)),
                ("textureSampleCompare", _) => format!("{}({}, {layer}, {}(vec2<f32>({})), f32({}), {})", n("c"), a(2), n("lod"), a(2), rest[0], off(1)),
                ("textureSampleCompareLevel", _) => format!("{}({}, {layer}, 0.0f, f32({}), {})", n("c"), a(2), rest[0], off(1)),
                ("textureGather", 1) => format!("{}({}, {}, {layer}, {})", n("g"), a(0), a(3), off(0)),
                ("textureGather", _) => format!("{}(0i, {}, {layer}, {})", n("g"), a(2), off(0)),
                ("textureGatherCompare", _) => format!("{}({}, {layer}, f32({}), {})", n("gc"), a(2), rest[0], off(1)),
                _ => unreachable!(),
            };
            code.replace_range(s..e, &rep);
        }
    }
    code.push('\n');
    code.push_str(&helpers(var, ls, kind, fragment));
    Ok(code)
}

fn piece_test(p: &LargePiece, k: usize) -> String {
    format!(
        "  if (layer >= {l0}i && layer < {l1}i && l >= {v0}i && l < {v1}i) {{ let s = u32(l - {v0}i); let o = vec2<i32>({x0}i >> s, {y0}i >> s); let e = max(vec2<i32>({w}i >> s, {h}i >> s), vec2<i32>(1i)); let q = i - o; if (all(q >= vec2<i32>(0i)) && all(q < e)) {{ return LOAD{k}; }} }}\n",
        l0 = p.layer0,
        l1 = p.layer0 + p.layers,
        v0 = p.level0,
        v1 = p.level0 + p.levels,
        x0 = p.x0,
        y0 = p.y0,
        w = p.width,
        h = p.height,
    )
}

fn helpers(var: &str, ls: &LargeSampler, kind: char, fragment: bool) -> String {
    let n = |s: &str| format!("_wl{s}_{var}");
    let (ty, zero) = match kind {
        'i' => ("vec4<i32>", "vec4<i32>(0i)"),
        'u' => ("vec4<u32>", "vec4<u32>(0u)"),
        'd' => ("f32", "0.0f"),
        _ => ("vec4<f32>", "vec4<f32>(0.0f)"),
    };
    let st = format!("_u._w_smp[{}u]", ls.index);
    let mut o = String::new();
    // The texel `i` of layer `layer` of the level `l` of the sampler's view.
    o += &format!("fn {}(i: vec2<i32>, layer: i32, lv: i32) -> {ty} {{\n  let l = lv + {}i;\n", n("t"), ls.base);
    for (k, p) in ls.pieces.iter().enumerate() {
        o += &piece_test(p, k).replace(&format!("LOAD{k}"), &format!("textureLoad({var}_lp{k}, q, layer - {}i, l - {}i)", p.layer0, p.level0));
    }
    o += &format!("  return {zero};\n}}\n");
    o += &format!("fn {}(lv: i32) -> vec2<u32> {{ let l = u32(lv + {}i); return vec2<u32>(max({}u >> l, 1u), max({}u >> l, 1u)); }}\n", n("d"), ls.base, ls.width, ls.height);
    // (Implicit levels of detail outside fragment shaders: level 0.)
    if fragment {
        o += &format!(
            "fn {}(uv: vec2<f32>) -> f32 {{ let sz = vec2<f32>({}(0i)); return log2(max(length(dpdx(uv * sz)), length(dpdy(uv * sz)))); }}\n",
            n("lod"),
            n("d")
        );
    } else {
        o += &format!("fn {}(uv: vec2<f32>) -> f32 {{ return 0.0f; }}\n", n("lod"));
    }
    o += &format!(
        "fn {}(dx: vec2<f32>, dy: vec2<f32>) -> f32 {{ let sz = vec2<f32>({}(0i)); return log2(max(length(dx * sz), length(dy * sz))); }}\n",
        n("lodg"),
        n("d")
    );
    if kind == 'i' || kind == 'u' {
        return o;
    }
    // The texel of the wrap modes: `None`-like border as a flag.
    o += &format!(
        "fn {}(c: vec2<i32>, sz: vec2<i32>, st: _WSmpState, b: ptr<function, bool>) -> vec2<i32> {{
  var w = c;
  for (var a = 0u; a < 2u; a++) {{
    var m = (st.p.w >> (2u * a)) & 3i;
    if ((st.p.y & (128i << a)) != 0i) {{ m = 4i; }}
    if ((st.p.y & (16i << a)) != 0i) {{ m = 3i; }}
    let x = c[a];
    let s = sz[a];
    if (m == 0i) {{ w[a] = ((x % s) + s) % s; }}
    else if (m == 1i) {{ w[a] = clamp(x, 0i, s - 1i); }}
    else if (m == 2i) {{ let p = ((x % (2i * s)) + 2i * s) % (2i * s); w[a] = select(p, 2i * s - 1i - p, p >= s); }}
    else if (m == 4i) {{ w[a] = clamp(select(x, -1i - x, x < 0i), 0i, s - 1i); }}
    else {{ if (x < 0i || x >= s) {{ *b = true; }} w[a] = clamp(x, 0i, s - 1i); }}
  }}
  return w;
}}\n",
        n("w")
    );
    let tap_ty = if kind == 'd' { "f32" } else { "vec4<f32>" };
    let border = if kind == 'd' { "st.border.x" } else { "st.border" };
    o += &format!(
        "fn {}(c: vec2<i32>, layer: i32, l: i32, st: _WSmpState) -> {tap_ty} {{ let sz = vec2<i32>({}(l)); var b = false; let w = {}(c, sz, st, &b); if (b) {{ return {border}; }} return {}(w, layer, l); }}\n",
        n("tap"),
        n("d"),
        n("w"),
        n("t")
    );
    o += &format!(
        "fn {}(a: {tap_ty}, b: {tap_ty}, f: f32, st: _WSmpState) -> {tap_ty} {{ let r = (st.p.w >> 13u) & 3i; if (r == 1i) {{ return min(a, b); }} if (r == 2i) {{ return max(a, b); }} return mix(a, b, f); }}\n",
        n("mx")
    );
    // Texel coordinates u = wt * s + offset of level l, then GL_CLAMP's clamp (GL 4.6 8.14.1, 8.14.2: the offset is part of
    // u before the wrap mode applies) to [0, N] (nearest filtering: to the last texel, table 8.28's clamp(coord, 0, N - 1)).
    o += &format!(
        "fn {}(uv: vec2<f32>, l: i32, lin: bool, off: vec2<i32>, st: _WSmpState) -> vec2<f32> {{
  let sz = vec2<f32>({}(l));
  var u = uv * sz + vec2<f32>(off);
  for (var a = 0u; a < 2u; a++) {{ if ((st.p.y & (16i << a)) != 0i) {{ u[a] = clamp(u[a], 0.0f, select(sz[a], sz[a] - 0.5f, !lin)); }} }}
  return u;
}}\n",
        n("u"),
        n("d")
    );
    // One level: nearest or bilinear; `cmp`: a depth comparison of each texel against `dref` first.
    let cmp_tap = |c: &str| {
        if kind == 'd' {
            format!("select(1.0f, {n_cmp}(dref, {n_tap}({c}, layer, l, st), st), comp)", n_cmp = n("op"), n_tap = n("tap"))
        } else {
            format!("{}({c}, layer, l, st)", n("tap"))
        }
    };
    if kind == 'd' {
        o += &format!(
            "fn {}(dref: f32, t: f32, st: _WSmpState) -> f32 {{ let f = (st.p.w >> 10u) & 7i; var r = false; switch f {{ case 0i: {{ r = false; }} case 1i: {{ r = dref < t; }} case 2i: {{ r = dref == t; }} case 3i: {{ r = dref <= t; }} case 4i: {{ r = dref > t; }} case 5i: {{ r = dref != t; }} case 6i: {{ r = dref >= t; }} default: {{ r = true; }} }} return select(0.0f, 1.0f, r); }}\n",
            n("op")
        );
    }
    let sig_cmp = if kind == 'd' { ", dref: f32, comp: bool" } else { "" };
    o += &format!(
        "fn {}(uv: vec2<f32>, layer: i32, l: i32, lin: bool, off: vec2<i32>, st: _WSmpState{sig_cmp}) -> {tap_ty} {{
  let u = {}(uv, l, lin, off, st);
  if (!lin) {{ return {}; }}
  let c = u - vec2<f32>(0.5f);
  let i0 = vec2<i32>(floor(c));
  let f = c - floor(c);
  return {mx}({mx}({}, {}, f.x, st), {mx}({}, {}, f.x, st), f.y, st);
}}\n",
        n("lev"),
        n("u"),
        cmp_tap("vec2<i32>(floor(u))"),
        cmp_tap("i0"),
        cmp_tap("i0 + vec2<i32>(1i, 0i)"),
        cmp_tap("i0 + vec2<i32>(0i, 1i)"),
        cmp_tap("i0 + vec2<i32>(1i, 1i)"),
        mx = n("mx"),
    );
    // The level of detail: the sampler's mip filter between the levels of the view.
    let pass_cmp = if kind == 'd' { ", dref, comp" } else { "" };
    let body = format!(
        "  let st = {st};
  let nl = {levels}i;
  let mip = (st.p.w >> 8u) & 3i;
  let magLin = (st.p.w & 64i) != 0i;
  let minLin = (st.p.w & 128i) != 0i;
  let lam = clamp(lambda, st.l.x, st.l.y);
  let c = select(0.0f, 0.5f, magLin && mip == 1i);
  if (lam <= c || mip == 0i || nl <= 1i) {{ return {lev}(uv, layer, 0i, select(magLin, minLin, lam > c), off, st{pass_cmp}); }}
  let q = f32(nl - 1i);
  if (mip == 1i) {{ return {lev}(uv, layer, i32(clamp(ceil(lam + 0.5f) - 1.0f, 0.0f, q)), minLin, off, st{pass_cmp}); }}
  let lc = min(lam, q);
  let d0 = i32(floor(lc));
  let a = {lev}(uv, layer, d0, minLin, off, st{pass_cmp});
  if (lc == floor(lc)) {{ return a; }}
  return {mx}(a, {lev}(uv, layer, min(d0 + 1i, nl - 1i), minLin, off, st{pass_cmp}), lc - floor(lc), st);\n",
        levels = ls.levels,
        lev = n("lev"),
        mx = n("mx"),
    );
    if kind == 'd' {
        // (A depth texture without comparison reads like a float one: the depth in the first component.)
        o += &format!("fn {}(uv: vec2<f32>, layer: i32, lambda: f32, off: vec2<i32>) -> f32 {{\n  let dref = 0.0f;\n  let comp = false;\n{body}}}\n", n("s"));
        o += &format!("fn {}(uv: vec2<f32>, layer: i32, lambda: f32, dref: f32, off: vec2<i32>) -> f32 {{\n  let comp = true;\n{body}}}\n", n("c"));
        o += &format!(
            "fn {}(uv: vec2<f32>, layer: i32, dref: f32, off: vec2<i32>) -> vec4<f32> {{ let st = {st}; let i0 = vec2<i32>(floor({}(uv, 0i, true, off, st) - vec2<f32>(0.5f))); let l = 0i; let comp = true; return vec4<f32>({}, {}, {}, {}); }}\n",
            n("gc"),
            n("u"),
            cmp_tap("i0 + vec2<i32>(0i, 1i)"),
            cmp_tap("i0 + vec2<i32>(1i, 1i)"),
            cmp_tap("i0 + vec2<i32>(1i, 0i)"),
            cmp_tap("i0"),
        );
        o += &format!(
            "fn {}(k: i32, uv: vec2<f32>, layer: i32, off: vec2<i32>) -> vec4<f32> {{ let st = {st}; let i0 = vec2<i32>(floor({}(uv, 0i, true, off, st) - vec2<f32>(0.5f))); let l = 0i; let dref = 0.0f; let comp = false; return vec4<f32>({}, {}, {}, {}); }}\n",
            n("g"),
            n("u"),
            cmp_tap("i0 + vec2<i32>(0i, 1i)"),
            cmp_tap("i0 + vec2<i32>(1i, 1i)"),
            cmp_tap("i0 + vec2<i32>(1i, 0i)"),
            cmp_tap("i0"),
        );
    } else {
        o += &format!("fn {}(uv: vec2<f32>, layer: i32, lambda: f32, off: vec2<i32>) -> vec4<f32> {{\n{body}}}\n", n("s"));
        o += &format!(
            "fn {}(k: i32, uv: vec2<f32>, layer: i32, off: vec2<i32>) -> vec4<f32> {{ let st = {st}; let i0 = vec2<i32>(floor({}(uv, 0i, true, off, st) - vec2<f32>(0.5f))); let l = 0i; return vec4<f32>({}[k], {}[k], {}[k], {}[k]); }}\n",
            n("g"),
            n("u"),
            cmp_tap("i0 + vec2<i32>(0i, 1i)"),
            cmp_tap("i0 + vec2<i32>(1i, 1i)"),
            cmp_tap("i0 + vec2<i32>(1i, 0i)"),
            cmp_tap("i0"),
        );
    }
    o
}

/// The text of the function `name` in `code`: (start, end).
fn function_at(code: &str, name: &str) -> Option<(usize, usize)> {
    let start = code.find(&format!("fn {name}("))?;
    let open = start + code[start..].find('{')?;
    let mut depth = 0i32;
    for (j, ch) in code[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some((start, open + j + 1));
                }
            }
            _ => {}
        }
    }
    None
}

/// A cube sampler of a texture held in pieces: it is filtered by hand face by face (the `ns_cube` variant, seamless or not), by helpers that take the
/// faces as a 2D array texture `t`. Those helpers are copied for the sampler with their reads of `t` made reads of the pieces, and the sampler's lookups
/// call the copies; the sizes of the texture are constants.
fn rewrite_cube(code: &str, var: &str, ls: &LargeSampler, kind: char, fragment: bool) -> String {
    use regex::Regex;
    let mut code = code.to_string();
    let re_fn = Regex::new(r"fn (_w[A-Za-z0-9_]*)\(t: (texture_2d_array<f32>|texture_depth_2d_array)").unwrap();
    let names: Vec<String> = re_fn.captures_iter(&code).map(|c| c[1].to_string()).collect();
    let clone_name = |n: &str| format!("{n}__l{var}");
    let rename = |text: &str| -> String {
        let mut out = text.to_string();
        for n in &names {
            let re = Regex::new(&format!(r"\b{}\b", regex::escape(n))).unwrap();
            out = re.replace_all(&out, clone_name(n).as_str()).into_owned();
        }
        out
    };
    let mut clones = String::new();
    for n in &names {
        let Some((s, e)) = function_at(&code, n) else { continue };
        let mut f = rename(&code[s..e]);
        f = f.replace("textureLoad(t, ", &format!("_wlt_{var}("));
        f = f.replace("textureDimensions(t, ", &format!("_wld_{var}("));
        f = f.replace("textureDimensions(t)", &format!("_wld_{var}(0i)"));
        f = f.replace("textureNumLevels(t)", &format!("{}u", ls.levels));
        f = f.replace("textureNumLayers(t)", &format!("{}u", ls.layers));
        clones.push_str(&f);
        clones.push('\n');
    }
    // The sampler's lookups by hand call the copies.
    for w in [format!("_wnsc_{var}"), format!("_wnsg_{var}")] {
        if let Some((s, e)) = function_at(&code, &w) {
            let f = rename(&code[s..e]);
            code.replace_range(s..e, &f);
        }
    }
    // Size queries of the sampler's own variable.
    for (name, at) in [("textureDimensions", 0usize), ("textureNumLevels", 0), ("textureNumLayers", 0)] {
        loop {
            let found = calls(&code, name, var, at);
            let Some((s, e, args)) = found.into_iter().next() else { break };
            let rep = match name {
                "textureDimensions" => format!("_wld_{var}(i32({}))", args.get(1).cloned().unwrap_or_else(|| "0i".to_string())),
                "textureNumLevels" => format!("{}u", ls.levels),
                _ => format!("{}u", ls.layers / 6),
            };
            code.replace_range(s..e, &rep);
        }
    }
    code.push('\n');
    code.push_str(&clones);
    code.push_str(&helpers(var, ls, kind, fragment));
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gl_clamp_applies_after_the_texel_offset() {
        let ls = LargeSampler { index: 0, width: 16384, height: 4, layers: 1, levels: 1, base: 0, pieces: Vec::new() };
        let h = helpers("t0", &ls, 'f', true);
        // u = wt * s + offset, then GL_CLAMP's clamp to [0, N] (nearest: N - 1/2, the last texel), GL 4.6 8.14.1 / table 8.28.
        assert!(h.contains("var u = uv * sz + vec2<f32>(off);"), "{h}");
        assert!(h.contains("u[a] = clamp(u[a], 0.0f, select(sz[a], sz[a] - 0.5f, !lin));"), "{h}");
        assert!(!h.contains("clamp(u[a], 0.0f, 1.0f)"), "{h}");
        // Gathers take the linear footprint of the clamped coordinates.
        assert!(h.contains("let i0 = vec2<i32>(floor(_wlu_t0(uv, 0i, true, off, st) - vec2<f32>(0.5f)));"), "{h}");
    }
}
