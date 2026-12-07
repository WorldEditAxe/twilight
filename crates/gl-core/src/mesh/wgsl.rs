//! Generation of the shaders of the mesh / task emulation: GLSL mesh and task shaders rewritten to compute shaders,
//! the vertex shader pulling primitives from the records, and the prep shader (see `mod.rs`).
//!
//! Ports `src/gl/mesh/wgsl.ts` (the generated sources are GLSL, as in the TS; the file keeps its name).

use regex::{NoExpand, Regex};

use super::constants::*;

/// A regex compiled once.
macro_rules! lazy_re {
    ($pat:expr) => {{
        static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        RE.get_or_init(|| Regex::new($pat).expect("mesh regex"))
    }};
}

pub const QUALS: &str = "flat|smooth|noperspective|centroid|sample|perprimitiveEXT|perprimitiveNV|highp|mediump|lowp|invariant|precise";

const MARK: char = '\u{1}';

fn is_word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Index of the bracket closing the one at `open` (`None` if unbalanced).
pub fn match_close(s: &str, open: usize) -> Option<usize> {
    let b = s.as_bytes();
    let o = b[open];
    let c = match o {
        b'[' => b']',
        b'(' => b')',
        _ => b'}',
    };
    let mut depth = 0i64;
    for (i, &ch) in b.iter().enumerate().skip(open) {
        if ch == o {
            depth += 1;
        } else if ch == c {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

/// The matches of `re` (a pattern starting with the identifier `name`) that are a whole identifier, not a member
/// (JS `(?<![\w.])`).
fn ident_matches<'a>(s: &'a str, re: &Regex) -> Vec<regex::Match<'a>> {
    let mut v = Vec::new();
    let mut pos = 0;
    while pos <= s.len() {
        let Some(m) = re.find_at(s, pos) else { break };
        let prev = if m.start() > 0 { s.as_bytes()[m.start() - 1] } else { b' ' };
        if is_word(prev) || prev == b'.' {
            pos = m.start() + 1;
            continue;
        }
        pos = m.end().max(m.start() + 1);
        v.push(m);
    }
    v
}

/// Replaces `name[expr]` (a whole identifier, not a member) by f(expr).
pub fn replace_indexed(s: &str, name: &str, f: &dyn Fn(&str) -> String) -> String {
    let re = Regex::new(&format!(r"{}\s*\[", regex::escape(name))).expect("indexed regex");
    let mut out = String::new();
    let mut last = 0;
    let mut pos = 0;
    while pos <= s.len() {
        let Some(m) = re.find_at(s, pos) else { break };
        let prev = if m.start() > 0 { s.as_bytes()[m.start() - 1] } else { b' ' };
        if is_word(prev) || prev == b'.' {
            pos = m.start() + 1;
            continue;
        }
        let open = m.end() - 1;
        let Some(close) = match_close(s, open) else { break };
        out.push_str(&s[last..m.start()]);
        out.push_str(&f(&replace_indexed(&s[open + 1..close], name, f)));
        last = close + 1;
        pos = close + 1;
    }
    out.push_str(&s[last..]);
    out
}

/// Replaces the identifier `name` (not a member) by `to`.
pub fn replace_ident(s: &str, name: &str, to: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::new();
    let mut last = 0;
    for (i, _) in s.match_indices(name) {
        if i < last {
            continue;
        }
        let prev = if i > 0 { b[i - 1] } else { b' ' };
        let next = b.get(i + name.len()).copied().unwrap_or(b' ');
        if is_word(prev) || prev == b'.' || is_word(next) {
            continue;
        }
        out.push_str(&s[last..i]);
        out.push_str(to);
        last = i + name.len();
    }
    out.push_str(&s[last..]);
    out
}

/// Replaces each call `name(args)` (with its trailing ';' when present) by f(args).
pub fn replace_calls(s: &str, name: &str, f: &dyn Fn(&str) -> String) -> String {
    let re = Regex::new(&format!(r"{}\s*\(", regex::escape(name))).expect("call regex");
    let mut out = String::new();
    let mut last = 0;
    for m in ident_matches(s, &re) {
        if m.start() < last {
            continue;
        }
        let open = m.end() - 1;
        let Some(close) = match_close(s, open) else { break };
        let mut end = close + 1;
        let rest = &s[end..];
        let trimmed = rest.trim_start();
        if trimmed.starts_with(';') {
            end += rest.len() - trimmed.len() + 1;
        }
        out.push_str(&s[last..m.start()]);
        out.push_str(&f(&s[open + 1..close]));
        last = end;
    }
    out.push_str(&s[last..]);
    out
}

pub fn strip_comments(s: &str) -> String {
    let blanked = lazy_re!(r"/\*[\s\S]*?\*/").replace_all(s, |c: &regex::Captures| c[0].chars().map(|ch| if ch == '\n' { '\n' } else { ' ' }).collect::<String>());
    lazy_re!(r"//[^\n]*").replace_all(&blanked, NoExpand("")).into_owned()
}

/// Inserts `text` after the #version / #extension / #pragma lines at the top.
pub fn insert_after_header(s: &str, text: &str) -> String {
    let mut lines: Vec<&str> = s.split('\n').collect();
    let mut at = 0;
    for (i, line) in lines.iter().enumerate() {
        if lazy_re!(r"^\s*#\s*(version|extension|pragma)\b").is_match(line) {
            at = i + 1;
        } else if lazy_re!(r"\S").is_match(line) && !lazy_re!(r"^\s*#").is_match(line) {
            break;
        }
    }
    lines.insert(at, text);
    lines.join("\n")
}

/// #define lines, struct declarations and constants at global scope (for the generated vertex shader).
pub fn global_declarations(s: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for line in s.split('\n') {
        if lazy_re!(r"^\s*#\s*define\b").is_match(line) {
            out.push(line.to_string());
        }
    }
    let b = s.as_bytes();
    let (mut depth, mut start, mut i) = (0i64, 0usize, 0usize);
    while i < b.len() {
        let ch = b[i];
        if ch == b'#' && depth == 0 {
            i = s[i..].find('\n').map_or(s.len(), |n| i + n);
            start = i + 1;
            i += 1;
            continue;
        }
        if ch == b'{' {
            depth += 1;
        } else if ch == b'}' {
            depth -= 1;
            if depth == 0 {
                let stmt = &s[start.min(i + 1)..i + 1];
                if lazy_re!(r"^\s*struct\s+\w+\s*\{").is_match(stmt) {
                    let Some(semi) = s[i..].find(';').map(|n| i + n) else { break };
                    out.push(s[start..semi + 1].trim().to_string());
                    i = semi;
                }
                start = i + 1;
            }
        } else if ch == b';' && depth == 0 {
            let stmt = s[start.min(i + 1)..i + 1].trim();
            if lazy_re!(r"^const\b").is_match(stmt) {
                out.push(stmt.to_string());
            }
            start = i + 1;
        }
        i += 1;
    }
    out.join("\n")
}

/// `layout(local_size_x = ...) in;` (1 for a missing dimension); `Err` for a size that is not a number.
pub fn parse_local_size(s: &str) -> Result<[i64; 3], String> {
    let mut ls = [1i64; 3];
    if let Some(c) = lazy_re!(r"layout\s*\(([^)]*local_size[^)]*)\)\s*in\s*;").captures(s) {
        for part in c[1].split(',') {
            let mut kv = part.split('=').map(str::trim);
            let (k, v) = (kv.next().unwrap_or(""), kv.next());
            if let Some(i) = ["local_size_x", "local_size_y", "local_size_z"].iter().position(|x| *x == k) {
                // (The TS `Number(v)`: a non-numeric size makes NaN, which fails at the shader compile.)
                ls[i] = v.and_then(|v| v.parse::<i64>().ok()).ok_or_else(|| "the work group size must be a literal".to_string())?;
            }
        }
    }
    Ok(ls)
}

fn payload_re() -> &'static Regex {
    lazy_re!(r"\btaskPayloadSharedEXT\s+(\w+)\s+(\w+)\s*((?:\[[^\]]*\]\s*)*);")
}

/// `PAYLOAD_RE.test(s)`.
pub fn has_payload(s: &str) -> bool {
    payload_re().is_match(s)
}

fn no_ws(s: &str) -> String {
    lazy_re!(r"\s+").replace_all(s, NoExpand("")).into_owned()
}

pub fn strip_mesh_extension(src: &str) -> String {
    let s = strip_comments(src);
    lazy_re!(r"(?m)^[ \t]*#[ \t]*extension[ \t]+GL_(EXT|NV)_mesh_shader[^\n]*$").replace_all(&s, NoExpand("")).into_owned()
}

/// Rewrites a GLSL task shader into the compute shader storing its payload and mesh work group counts (`Err`: the
/// message of the info log).
pub fn rewrite_task_shader(src: &str) -> Result<TaskShaderInfo, String> {
    let mut s = strip_mesh_extension(src);
    let local_size = parse_local_size(&s)?;
    if local_size[0] * local_size[1] * local_size[2] > MAX_TASK_INVOCATIONS {
        return Err(format!("the task work group size exceeds {MAX_TASK_INVOCATIONS} invocations"));
    }
    let mut payload: Option<PayloadDecl> = None;
    if let Some(pm) = payload_re().captures(&s) {
        let p = PayloadDecl { ty: pm[1].to_string(), name: pm[2].to_string(), arr: no_ws(&pm[3]) };
        let all = pm[0].to_string();
        let decl = format!(
            "shared {ty} {name}{arr};\nstruct _WTPayS {{ {ty} {name}{arr}; }};\nlayout(std430, binding = {PAY_BINDING}) writeonly buffer _WTPayB {{ _WTPayS _wt_pay[]; }};",
            ty = p.ty,
            name = p.name,
            arr = p.arr
        );
        s = s.replacen(&all, &decl, 1);
        payload = Some(p);
        if has_payload(&s) {
            return Err("only one taskPayloadSharedEXT variable is supported".to_string());
        }
    }
    s = replace_calls(&s, "EmitMeshTasksEXT", &|args| format!("{{ _wt_emit({args}); return; }}"));
    s = replace_ident(&s, "gl_DrawID", "int(_wm_drawid)");
    s = lazy_re!(r"\bvoid\s+main\s*\(").replace(&s, NoExpand("void _wt_main(")).into_owned();
    s = insert_after_header(
        &s,
        &format!(
            "uniform uint _wm_drawid;\nlayout(std430, binding = {CNT_BINDING}) writeonly buffer _WTCnt {{ uvec4 _wt_cnt[]; }};\nshared uvec3 _wt_n;\nvoid _wt_emit(uint x, uint y, uint z) {{ _wt_n = uvec3(x, y, z); }}\n"
        ),
    );
    let store = payload.as_ref().map_or(String::new(), |p| format!("    _wt_pay[g].{name} = {name};", name = p.name));
    let compute = format!(
        "{s}\nvoid main() {{\n  _wt_main();\n  barrier();\n  if (gl_LocalInvocationIndex == 0u) {{\n    uint g = gl_WorkGroupID.x + gl_NumWorkGroups.x * (gl_WorkGroupID.y + gl_NumWorkGroups.y * gl_WorkGroupID.z);\n    _wt_cnt[g] = uvec4(_wt_n, 0u);\n{store}\n  }}\n}}\n"
    );
    Ok(TaskShaderInfo { compute, local_size, payload })
}

fn members(list: &[MeshOutput]) -> String {
    list.iter().map(|o| format!("{} {}{};", o.ty, o.name, o.arr)).collect::<Vec<_>>().join(" ")
}

/// The record declarations (the vertex / primitive records and the payload buffer) of the mesh compute shader.
fn mesh_records(vertex_outputs: &[MeshOutput], primitive_outputs: &[MeshOutput], idx_type: &str, payload: &Option<PayloadDecl>) -> String {
    let pay = payload.as_ref().map_or(String::new(), |p| {
        format!(
            "struct _WTPayS {{ {ty} {name}{arr}; }};\nlayout(std430, binding = {PAY_BINDING}) readonly buffer _WTPayB {{ _WTPayS _wt_pay[]; }};",
            ty = p.ty,
            name = p.name,
            arr = p.arr
        )
    });
    format!(
        "\nstruct _WMV {{ vec4 _wp; float _wps; {vo} }};\nstruct _WMP {{ {idx_type} _wi; uint _wok; {po} }};\nlayout(std430, binding = {VTX_BINDING}) buffer _WMVtx {{ _WMV _wm_vtx[]; }};\nlayout(std430, binding = {PRIM_BINDING}) buffer _WMPrm {{ _WMP _wm_prm[]; }};\n{pay}\n",
        vo = members(vertex_outputs),
        po = members(primitive_outputs)
    )
}

/// JS `Number(v)` as far as the layout qualifiers of a mesh shader need it (`NaN` for anything else).
fn number(v: Option<&str>) -> f64 {
    v.and_then(|v| v.parse::<f64>().ok()).unwrap_or(f64::NAN)
}

/// Rewrites a GLSL mesh shader into the compute shader writing the records (see the file comment of `mod.rs`).
/// `with_task`: the variant launched by a task shader (work groups from the task table).
pub fn rewrite_mesh_shader(src: &str, with_task: bool) -> Result<MeshShaderInfo, String> {
    let mut s = strip_mesh_extension(src);
    let (mut max_vertices, mut max_primitives) = (0f64, 0f64);
    let mut prim: Option<MeshPrim> = None;
    s = lazy_re!(r"layout\s*\(([^)]*)\)\s*out\s*;")
        .replace_all(&s, |c: &regex::Captures| {
            let mut consumed = false;
            for part in c[1].split(',') {
                let mut kv = part.split('=').map(str::trim);
                let (k, v) = (kv.next().unwrap_or(""), kv.next());
                match k {
                    "max_vertices" => {
                        max_vertices = number(v);
                        consumed = true;
                    }
                    "max_primitives" => {
                        max_primitives = number(v);
                        consumed = true;
                    }
                    "triangles" => {
                        prim = Some(MeshPrim::Triangles);
                        consumed = true;
                    }
                    "lines" => {
                        prim = Some(MeshPrim::Lines);
                        consumed = true;
                    }
                    "points" => {
                        prim = Some(MeshPrim::Points);
                        consumed = true;
                    }
                    _ => {}
                }
            }
            if consumed { String::new() } else { c[0].to_string() }
        })
        .into_owned();
    let Some(prim) = prim else {
        return Err("the mesh shader declares no output primitive type (layout(triangles / lines / points) out)".to_string());
    };
    if !(max_vertices > 0.0) || max_vertices > MAX_MESH_VERTICES as f64 {
        return Err(format!("max_vertices must be in [1, {MAX_MESH_VERTICES}]"));
    }
    if !(max_primitives > 0.0) || max_primitives > MAX_MESH_PRIMITIVES as f64 {
        return Err(format!("max_primitives must be in [1, {MAX_MESH_PRIMITIVES}]"));
    }
    let (max_vertices, max_primitives) = (max_vertices as i64, max_primitives as i64);
    let ls = parse_local_size(&s)?;
    let wg = ls[0] * ls[1] * ls[2];
    if wg > MAX_MESH_INVOCATIONS {
        return Err(format!("the mesh work group size exceeds {MAX_MESH_INVOCATIONS} invocations"));
    }
    let globals = global_declarations(&s);
    let mark = MARK.to_string();
    // Redeclared built-in output blocks.
    let block_re = Regex::new(&format!(
        r"(?:(?:{QUALS})\s+)*out\s+gl_MeshPer(?:Vertex|Primitive)EXT\s*\{{[^}}]*\}}\s*gl_Mesh(?:Vertices|Primitives)EXT\s*\[\s*\w*\s*\]\s*;"
    ))
    .expect("block regex");
    s = block_re.replace_all(&s, NoExpand(&mark)).into_owned();
    let mut vertex_outputs: Vec<MeshOutput> = Vec::new();
    let mut primitive_outputs: Vec<MeshOutput> = Vec::new();
    let mut bad: Option<String> = None;
    let q = format!(r"(?:layout\s*\([^)]*\)\s*|(?:{QUALS})\s+)*");
    let out_re = Regex::new(&format!(r"({q})\bout\s+({q})(\w+)\s+(\w+)\s*\[\s*\w*\s*\]\s*((?:\[[^\]]*\]\s*)*);")).expect("output regex");
    s = out_re
        .replace_all(&s, |c: &regex::Captures| {
            let (q1, q2, ty, name, arr) = (&c[1], &c[2], &c[3], &c[4], &c[5]);
            if lazy_re!(r"^(bool|bvec\d|\w*sampler\w*|\w*image\w*)$").is_match(ty) {
                bad = Some(format!("mesh output '{name}' of type '{ty}' is not supported"));
                return String::new();
            }
            let quals = format!("{q1} {q2}");
            let per_prim = lazy_re!(r"\bperprimitive(EXT|NV)\b").is_match(&quals);
            let qs = lazy_re!(r"\bperprimitive(EXT|NV)\b").replace_all(&quals, NoExpand("")).into_owned();
            let qs = lazy_re!(r"\b(highp|mediump|lowp|invariant|precise)\b").replace_all(&qs, NoExpand("")).into_owned();
            let qs = lazy_re!(r"\s+").replace_all(&qs, NoExpand(" ")).trim().to_string();
            let qs = if per_prim && !lazy_re!(r"\bflat\b").is_match(&qs) { format!("{qs} flat").trim().to_string() } else { qs };
            let o = MeshOutput { name: name.to_string(), ty: ty.to_string(), arr: no_ws(arr), quals: qs };
            if per_prim { primitive_outputs.push(o) } else { vertex_outputs.push(o) }
            MARK.to_string()
        })
        .into_owned();
    if let Some(b) = bad {
        return Err(b);
    }
    if lazy_re!(r"\bout\s+\w+\s*\{").is_match(&s) {
        return Err("mesh output blocks are not supported".to_string());
    }
    if lazy_re!(r"\.gl_(ClipDistance|CullDistance|PrimitiveShadingRateEXT)\b").is_match(&s) {
        return Err("gl_ClipDistance, gl_CullDistance and gl_PrimitiveShadingRateEXT mesh outputs are not supported".to_string());
    }
    let mut payload: Option<PayloadDecl> = None;
    if let Some(pm) = payload_re().captures(&s) {
        let p = PayloadDecl { ty: pm[1].to_string(), name: pm[2].to_string(), arr: no_ws(&pm[3]) };
        let all = pm[0].to_string();
        s = s.replacen(&all, &mark, 1);
        payload = Some(p);
        if has_payload(&s) {
            return Err("only one taskPayloadSharedEXT variable is supported".to_string());
        }
    }
    let idx_type = prim.idx_type();
    let idx_name = match prim {
        MeshPrim::Triangles => "gl_PrimitiveTriangleIndicesEXT",
        MeshPrim::Lines => "gl_PrimitiveLineIndicesEXT",
        MeshPrim::Points => "gl_PrimitivePointIndicesEXT",
    };
    let uses_prims = lazy_re!(r"\bgl_MeshPrimitivesEXT\b").is_match(&s);
    let uses_view = lazy_re!(r"\bgl_ViewID_OVR\b").is_match(&s);
    s = replace_indexed(&s, idx_name, &|e| format!("_wm_prm[_wm_pb + ({e})]._wi"));
    s = replace_indexed(&s, "gl_MeshVerticesEXT", &|e| format!("_wm_vtx[_wm_vb + ({e})]"));
    s = lazy_re!(r"\.gl_Position\b").replace_all(&s, NoExpand("._wp")).into_owned();
    s = lazy_re!(r"\.gl_PointSize\b").replace_all(&s, NoExpand("._wps")).into_owned();
    s = replace_indexed(&s, "gl_MeshPrimitivesEXT", &|e| format!("_wm_prims[{e}]"));
    s = lazy_re!(r"\.gl_CullPrimitiveEXT\b").replace_all(&s, NoExpand("._wcull")).into_owned();
    s = lazy_re!(r"\.gl_PrimitiveID\b").replace_all(&s, NoExpand("._wpid")).into_owned();
    s = lazy_re!(r"\.gl_Layer\b").replace_all(&s, NoExpand("._wlayer")).into_owned();
    s = lazy_re!(r"\.gl_ViewportIndex\b").replace_all(&s, NoExpand("._wvp")).into_owned();
    for o in &vertex_outputs {
        s = replace_indexed(&s, &o.name, &|e| format!("_wm_vtx[_wm_vb + ({e})].{}", o.name));
    }
    for o in &primitive_outputs {
        s = replace_indexed(&s, &o.name, &|e| format!("_wm_prm[_wm_pb + ({e})].{}", o.name));
    }
    if let Some(p) = &payload {
        s = replace_ident(&s, &p.name, &format!("_wt_pay[_wt_t].{}", p.name));
    }
    s = replace_ident(&s, "SetMeshOutputsEXT", "_wm_set");
    s = replace_ident(&s, "gl_GlobalInvocationID", "(_wm_wgid * gl_WorkGroupSize + gl_LocalInvocationID)");
    s = replace_ident(&s, "gl_WorkGroupID", "_wm_wgid");
    s = replace_ident(&s, "gl_NumWorkGroups", "_wm_nwg");
    s = replace_ident(&s, "gl_DrawID", "int(_wm_drawid)");
    s = replace_ident(&s, "gl_ViewID_OVR", "_wm_view");
    s = lazy_re!(r"\bvoid\s+main\s*\(").replace(&s, NoExpand("void _wm_main(")).into_owned();
    let records = mesh_records(&vertex_outputs, &primitive_outputs, idx_type, &payload);
    // The records (whose types may be user structures) where the last replaced declaration was.
    let last_mark = s.rfind(MARK);
    if let Some(at) = last_mark {
        s = format!("{}{}{}", &s[..at], records, &s[at + MARK.len_utf8()..]).replace(MARK, "");
    }
    let prims = if uses_prims {
        format!("struct _WMPrim {{ bool _wcull; int _wpid; int _wlayer; int _wvp; }};\nshared _WMPrim _wm_prims[{max_primitives}];")
    } else {
        String::new()
    };
    let task_decls = if with_task {
        format!(
            "uniform uint _wt_ntask;\nlayout(std430, binding = {CNT_BINDING}) readonly buffer _WTCnt {{ uvec4 _wt_cnt[]; }};\nlayout(std430, binding = {OFF_BINDING}) readonly buffer _WTOff {{ uint _wt_off[]; }};"
        )
    } else {
        String::new()
    };
    let header = format!(
        "uniform uint _wm_drawid;\nuniform uint _wm_view;\nuniform uint _wm_gbase;\nuvec3 _wm_wgid;\nuvec3 _wm_nwg;\nuint _wm_vb;\nuint _wm_pb;\nuint _wt_t;\n{prims}\nshared uint _wm_nv;\nshared uint _wm_np;\nvoid _wm_set(uint v, uint p) {{ _wm_nv = v; _wm_np = p; }}\n{task_decls}\n{}",
        if last_mark.is_some() { "" } else { &records }
    );
    s = insert_after_header(&s, &header);
    let locate = if with_task {
        "  uint L = gl_WorkGroupID.x + 65535u * gl_WorkGroupID.y;\n  if (L >= _wt_off[_wt_ntask]) return;\n  uint lo = 0u, hi = _wt_ntask - 1u;\n  while (lo < hi) {\n    uint mid = (lo + hi + 1u) / 2u;\n    if (_wt_off[mid] <= L) lo = mid; else hi = mid - 1u;\n  }\n  _wt_t = lo;\n  uvec3 d = max(_wt_cnt[lo].xyz, uvec3(1u));\n  uint k = L - _wt_off[lo];\n  _wm_nwg = d;\n  _wm_wgid = uvec3(k % d.x, (k / d.x) % d.y, k / (d.x * d.y));"
    } else {
        "  uint L = gl_WorkGroupID.x + gl_NumWorkGroups.x * (gl_WorkGroupID.y + gl_NumWorkGroups.y * gl_WorkGroupID.z);\n  _wt_t = 0u;\n  _wm_wgid = gl_WorkGroupID;\n  _wm_nwg = gl_NumWorkGroups;"
    };
    let cull = if uses_prims { " && !_wm_prims[i]._wcull" } else { "" };
    let compute = format!(
        "{s}\nvoid main() {{\n{locate}\n  uint g = _wm_gbase + L;\n  _wm_vb = g * {max_vertices}u;\n  _wm_pb = g * {max_primitives}u;\n  _wm_main();\n  barrier();\n  uint np = min(_wm_np, {max_primitives}u);\n  for (uint i = gl_LocalInvocationIndex; i < {max_primitives}u; i += {wg}u) {{\n    _wm_prm[_wm_pb + i]._wok = (i < np{cull}) ? 1u : 0u;\n  }}\n}}\n"
    );
    Ok(MeshShaderInfo { compute, vertex_outputs, primitive_outputs, max_vertices, max_primitives, prim, local_size: ls, globals, uses_view, payload })
}

/// A fragment shader source of a mesh pipeline as a plain fragment shader.
pub fn mesh_fragment_source(src: &str) -> String {
    let s = lazy_re!(r"(?m)^[ \t]*#[ \t]*extension[ \t]+GL_(EXT|NV)_mesh_shader[^\n]*$").replace_all(src, NoExpand("")).into_owned();
    let s = lazy_re!(r"\bflat(\s+(?:\w+\s+)*?)perprimitive(EXT|NV)\b").replace_all(&s, |c: &regex::Captures| format!("flat{}", &c[1])).into_owned();
    lazy_re!(r"\bperprimitive(EXT|NV)\b(\s+flat\b)?").replace_all(&s, NoExpand("flat")).into_owned()
}

/// The vertex shader pulling primitive corners from the records of a mesh shader.
pub fn mesh_vertex_shader(m: &MeshShaderInfo) -> String {
    let vpp = m.prim.vpp();
    let idx_type = m.prim.idx_type();
    let view_ext = if m.uses_view { "#extension GL_OVR_multiview2 : require\nuniform uint _wm_vstride;" } else { "" };
    let outs = m.vertex_outputs.iter().chain(&m.primitive_outputs).map(|o| format!("{} out {} {}{};", o.quals, o.ty, o.name, o.arr)).collect::<Vec<_>>().join("\n");
    let view_off = if m.uses_view { format!("  t += gl_ViewID_OVR * _wm_vstride * {}u;", m.max_primitives) } else { String::new() };
    let corner = if vpp > 1 { "[c]" } else { "" };
    let vo = m.vertex_outputs.iter().map(|o| format!("  {n} = _wm_vtx[v].{n};", n = o.name)).collect::<Vec<_>>().join("\n");
    let po = m.primitive_outputs.iter().map(|o| format!("  {n} = _wm_prm[t].{n};", n = o.name)).collect::<Vec<_>>().join("\n");
    format!(
        "#version 450\n{view_ext}\n{globals}\nstruct _WMV {{ vec4 _wp; float _wps; {vm} }};\nstruct _WMP {{ {idx_type} _wi; uint _wok; {pm} }};\nlayout(std430, binding = {VTX_BINDING}) readonly buffer _WMVtx {{ _WMV _wm_vtx[]; }};\nlayout(std430, binding = {PRIM_BINDING}) readonly buffer _WMPrm {{ _WMP _wm_prm[]; }};\n{outs}\nvoid main() {{\n  uint t = uint(gl_VertexID) / {vpp}u;\n  uint c = uint(gl_VertexID) % {vpp}u;\n{view_off}\n  if (_wm_prm[t]._wok == 0u) {{ gl_Position = vec4(0.0, 0.0, 0.0, -1.0); return; }}\n  uint v = (t / {mp}u) * {mv}u + _wm_prm[t]._wi{corner};\n  gl_Position = _wm_vtx[v]._wp;\n  gl_PointSize = _wm_vtx[v]._wps;\n{vo}\n{po}\n}}\n",
        globals = m.globals,
        vm = members(&m.vertex_outputs),
        pm = members(&m.primitive_outputs),
        mp = m.max_primitives,
        mv = m.max_vertices
    )
}

/// Sums the mesh work groups of the task work groups: first mesh work group per task, indirect dispatch and draw
/// (TS `PREP_SHADER`).
pub fn prep_shader() -> String {
    format!(
        "#version 450\nlayout(local_size_x = 1) in;\nlayout(std430, binding = {CNT_BINDING}) readonly buffer _WTCnt {{ uvec4 _wt_cnt[]; }};\nlayout(std430, binding = {OFF_BINDING}) writeonly buffer _WTOff {{ uint _wt_off[]; }};\nlayout(std430, binding = {ARGS_BINDING}) writeonly buffer _WTArgs {{ uint _wt_args[]; }};\nuniform uint _wp_n;\nuniform uint _wp_cap;\nuniform uint _wp_vc;\nvoid main() {{\n  uint s = 0u;\n  for (uint i = 0u; i < _wp_n; i++) {{\n    _wt_off[i] = s;\n    uvec3 c = min(_wt_cnt[i].xyz, uvec3({MAX_MESH_GROUPS}u));\n    uint n = c.x * c.y * c.z;\n    s = (n > _wp_cap - s) ? _wp_cap : s + n;\n  }}\n  _wt_off[_wp_n] = s;\n  _wt_args[0] = min(s, 65535u);\n  _wt_args[1] = (s + 65534u) / 65535u;\n  _wt_args[2] = 1u;\n  _wt_args[3] = 0u;\n  _wt_args[4] = s * _wp_vc;\n  _wt_args[5] = 1u;\n  _wt_args[6] = 0u;\n  _wt_args[7] = 0u;\n}}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const MESH: &str = "#version 450\n#extension GL_EXT_mesh_shader : require\nlayout(local_size_x = 4) in;\nlayout(triangles, max_vertices = 3, max_primitives = 1) out;\nlayout(location = 0) out vec4 color[];\nvoid main() {\n  SetMeshOutputsEXT(3, 1);\n  gl_MeshVerticesEXT[gl_LocalInvocationIndex].gl_Position = vec4(0.0);\n  color[gl_LocalInvocationIndex] = vec4(1.0);\n  gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);\n}\n";

    #[test]
    fn mesh_rewrite() {
        let m = rewrite_mesh_shader(MESH, false).unwrap();
        assert_eq!((m.max_vertices, m.max_primitives, m.prim, m.local_size), (3, 1, MeshPrim::Triangles, [4, 1, 1]));
        assert_eq!(m.vertex_outputs.len(), 1);
        assert_eq!(m.vertex_outputs[0].name, "color");
        assert!(m.compute.contains("_wm_vtx[_wm_vb + (gl_LocalInvocationIndex)]._wp = vec4(0.0);"));
        assert!(m.compute.contains("_wm_vtx[_wm_vb + (gl_LocalInvocationIndex)].color = vec4(1.0);"));
        assert!(m.compute.contains("_wm_prm[_wm_pb + (0)]._wi = uvec3(0, 1, 2);"));
        assert!(m.compute.contains("void _wm_main("));
        assert!(!m.compute.contains('\u{1}'));
        let vs = mesh_vertex_shader(&m);
        assert!(vs.contains("layout(location = 0) out vec4 color;") || vs.contains("out vec4 color;"));
    }

    #[test]
    fn mesh_errors() {
        assert!(rewrite_mesh_shader("void main() {}", false).unwrap_err().contains("no output primitive type"));
        let big = MESH.replace("max_vertices = 3", "max_vertices = 300");
        assert!(rewrite_mesh_shader(&big, false).unwrap_err().contains("max_vertices"));
    }

    #[test]
    fn task_rewrite() {
        let t = "#extension GL_EXT_mesh_shader : require\nlayout(local_size_x = 2) in;\ntaskPayloadSharedEXT uint cnt;\nvoid main() { cnt = 1u; EmitMeshTasksEXT(1, 1, 1); }\n";
        let r = rewrite_task_shader(t).unwrap();
        assert!(r.compute.contains("_wt_emit(1, 1, 1); return; }"));
        assert_eq!(r.payload.as_ref().unwrap().name, "cnt");
        assert!(r.compute.contains("_wt_pay[g].cnt = cnt;"));
    }

    #[test]
    fn helpers() {
        assert_eq!(replace_ident("a.x x xx x", "x", "y"), "a.x y xx y");
        assert_eq!(replace_indexed("v[i[0]] w.v[1]", "v", &|e| format!("<{e}>")), "<i[0]> w.v[1]");
        assert_eq!(strip_comments("a /* b\nc */ d // e\nf"), "a     \n     d \nf");
        assert_eq!(mesh_fragment_source("perprimitiveEXT in vec4 c;"), "flat in vec4 c;");
    }
}
