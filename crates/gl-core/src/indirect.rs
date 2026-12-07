//! Indirect draws whose commands exist only on the GPU (written by shaders, copies or transform feedback): the
//! emulated draw paths size their buffers for CPU bounds of the command, and small compute passes ("patches") read
//! the command on the GPU and write the values the emulation needs (draw parameter records, pull uniforms, draw
//! headers, indirect draw / dispatch arguments). Port of `src/gl/indirect.ts` (the module generators; the types
//! `GpuIndirect` / `PatchWrite` are in `draw/types.rs`, the patch queue in `draw/indirect_patch.rs`).

use crate::draw::types::PatchWrite;

pub const PATCH_MAX_WRITES: usize = 64;
/// Bytes of the patch parameter uniform.
pub const PATCH_UNIFORM_BYTES: usize = 32 + PATCH_MAX_WRITES * 4;

/// WGSL helpers available to patch expressions: primitive counts of n sequence elements per draw mode.
const PRIM_FNS: &str = "fn _pr_points(n: u32) -> u32 { return n; }
fn _pr_lines(n: u32) -> u32 { return n / 2u; }
fn _pr_line_strip(n: u32) -> u32 { return select(0u, n - 1u, n >= 1u); }
fn _pr_line_loop(n: u32) -> u32 { return select(0u, n, n >= 2u); }
fn _pr_triangles(n: u32) -> u32 { return n / 3u; }
fn _pr_triangle_strip(n: u32) -> u32 { return select(0u, n - 2u, n >= 2u); }
fn _pr_triangle_fan(n: u32) -> u32 { return select(0u, n - 2u, n >= 2u); }
fn _pr_lines_adjacency(n: u32) -> u32 { return n / 4u; }
fn _pr_line_strip_adjacency(n: u32) -> u32 { return select(0u, n - 3u, n >= 3u); }
fn _pr_triangles_adjacency(n: u32) -> u32 { return n / 6u; }
fn _pr_triangle_strip_adjacency(n: u32) -> u32 { return select(0u, (n - 4u) / 2u, n >= 6u); }
fn _groups_x(t: u32) -> u32 { return min((t + 63u) / 64u, 65535u); }
fn _groups_y(t: u32) -> u32 { let g = (t + 63u) / 64u; return select(1u, (g + 65534u) / 65535u, g > 0u); }";

/// Compute module of a patch: reads the command (elements: count, instances, first index, base vertex, base
/// instance; arrays: count, instances, first, base instance), applies the draw count of *IndirectCount draws and
/// the CPU bounds, then performs the writes. Destination words are uniform parameters (TS `indirectPatchModule`).
pub fn indirect_patch_module(writes: &[PatchWrite], dsts: u32) -> String {
    gl_shader::tag_wgsl!(
        "single-invocation compute pass that reads an indirect draw or dispatch command written on the GPU and \
         writes the values the emulated draw paths need from it (draw parameter records, pull uniforms, draw \
         headers, indirect arguments).",
        indirect_patch_module_text(writes, dsts)
    )
}

/// The lines of a patch module that read the command and apply the draw count and the CPU bounds (the values the writes' expressions
/// are over: `n`, `inst`, `first`, `fi`, `bv`, `bi`, `ioff`), from the parameters `p`.
fn patch_prologue() -> Vec<String> {
    [
        "  let o = p.o;",
        "  var n = cmd[o];",
        "  var inst = cmd[o + 1u];",
        "  var first = 0u; var fi = 0u; var bv = 0i; var bi = 0u;",
        "  if (p.indexed != 0u) { fi = cmd[o + 2u]; bv = bitcast<i32>(cmd[o + 3u]); bi = cmd[o + 4u]; } else { first = cmd[o + 2u]; bi = cmd[o + 3u]; }",
        "  if (p.cw != 0xffffffffu && p.drawId >= cnt[p.cw]) { n = 0u; inst = 0u; }",
        "  n = min(n, p.nMax); inst = min(inst, p.instMax);",
        "  let ioff = p.ibase + fi * p.isz;",
        "  _ = first; _ = fi; _ = bv; _ = bi; _ = ioff;",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

fn indirect_patch_module_text(writes: &[PatchWrite], dsts: u32) -> String {
    let mut lines: Vec<String> = vec![
        format!("struct _P {{ o: u32, indexed: u32, isz: u32, drawId: u32, cw: u32, nMax: u32, instMax: u32, ibase: u32, w: array<vec4<u32>, {}> }}", PATCH_MAX_WRITES / 4),
        "@group(0) @binding(0) var<storage, read> cmd: array<u32>;".into(),
        "@group(0) @binding(1) var<storage, read> cnt: array<u32>;".into(),
        "@group(0) @binding(2) var<uniform> p: _P;".into(),
    ];
    for d in 0..dsts {
        lines.push(format!("@group(0) @binding({}) var<storage, read_write> d{d}: array<u32>;", 3 + d));
    }
    lines.push(PRIM_FNS.into());
    let mut body = patch_prologue();
    for (k, w) in writes.iter().enumerate() {
        body.push(format!("  d{}[p.w[{}][{}]] = {};", w.dst, k >> 2, k & 3, w.expr));
    }
    lines.push(format!("@compute @workgroup_size(1)\nfn main() {{\n{}\n}}", body.join("\n")));
    lines.join("\n")
}

/// Words of the parameters a bulk patch (see [`indirect_bulk_patch_module`]) reads before its writes' destination words.
pub const BULK_PATCH_HEAD_WORDS: usize = 9;

/// Compute module of many patches of one shape at once: patch `i` is a record of [`BULK_PATCH_HEAD_WORDS`] + `writes.len()` words
/// in the upload arena (`d0`) from word `bk.base` on (an `active` flag, the parameters of [`patch_uniform_bytes`], then the
/// destination word of each write), and invocation `i` does what the single-invocation module of [`indirect_patch_module`] does
/// for it. Records that are zero (not active) do nothing.
pub fn indirect_bulk_patch_module(writes: &[PatchWrite], dsts: u32) -> String {
    gl_shader::tag_wgsl!(
        "compute pass that, for each of many records in the upload arena, reads an indirect draw command written on the \
         GPU and writes the values the emulated draw paths need from it (draw headers, indirect arguments).",
        indirect_bulk_patch_module_text(writes, dsts)
    )
}

fn indirect_bulk_patch_module_text(writes: &[PatchWrite], dsts: u32) -> String {
    let stride = BULK_PATCH_HEAD_WORDS + writes.len();
    let mut lines: Vec<String> = vec![
        "struct _P { o: u32, indexed: u32, isz: u32, drawId: u32, cw: u32, nMax: u32, instMax: u32, ibase: u32 }".into(),
        "struct _B { base: u32, a: u32, b: u32, c: u32 }".into(),
        "@group(0) @binding(0) var<storage, read> cmd: array<u32>;".into(),
        "@group(0) @binding(1) var<storage, read> cnt: array<u32>;".into(),
        "@group(0) @binding(2) var<uniform> bk: _B;".into(),
    ];
    for d in 0..dsts {
        lines.push(format!("@group(0) @binding({}) var<storage, read_write> d{d}: array<u32>;", 3 + d));
    }
    lines.push(PRIM_FNS.into());
    let mut body: Vec<String> = vec![
        format!("  let s = bk.base + gid.x * {stride}u;"),
        "  if (d0[s] == 0u) { return; }".into(),
        "  let p = _P(d0[s + 1u], d0[s + 2u], d0[s + 3u], d0[s + 4u], d0[s + 5u], d0[s + 6u], d0[s + 7u], d0[s + 8u]);".into(),
    ];
    body.extend(patch_prologue());
    for (k, w) in writes.iter().enumerate() {
        body.push(format!("  d{}[d0[s + {}u]] = {};", w.dst, BULK_PATCH_HEAD_WORDS + k, w.expr));
    }
    lines.push(format!("@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {{\n{}\n}}", body.join("\n")));
    lines.join("\n")
}

/// The record of a bulk patch of `ind` writing to the destination words `words` (see [`indirect_bulk_patch_module`]), in `out` (which
/// is `BULK_PATCH_HEAD_WORDS + words.len()` words long).
pub fn bulk_patch_record(ind: &PatchCommand, words: impl Iterator<Item = u32>, out: &mut [u32]) {
    let head = [1, ind.offset as u32 >> 2, u32::from(ind.indexed), ind.index_size, ind.draw_id, ind.count_word, ind.n_max, ind.inst_max, ind.index_base];
    out[..BULK_PATCH_HEAD_WORDS].copy_from_slice(&head);
    for (slot, w) in out[BULK_PATCH_HEAD_WORDS..].iter_mut().zip(words) {
        *slot = w;
    }
}

/// What a patch's command is (TS `patchUniform`'s first argument).
#[derive(Clone, Copy, Debug)]
pub struct PatchCommand {
    /// Byte offset of the command.
    pub offset: u64,
    pub indexed: bool,
    pub index_size: u32,
    pub draw_id: u32,
    /// Word of the draw count in the count buffer; 0xffffffff: none.
    pub count_word: u32,
    pub n_max: u32,
    pub inst_max: u32,
    pub index_base: u32,
}

/// The parameter uniform of a patch (TS `patchUniform`).
pub fn patch_uniform(ind: &PatchCommand, words: &[u32]) -> Vec<u32> {
    let mut u = vec![0u32; PATCH_UNIFORM_BYTES / 4];
    let head = [ind.offset as u32 >> 2, u32::from(ind.indexed), ind.index_size, ind.draw_id, ind.count_word, ind.n_max, ind.inst_max, ind.index_base];
    u[..8].copy_from_slice(&head);
    for (i, w) in words.iter().enumerate() {
        u[8 + i] = *w;
    }
    u
}

/// [`patch_uniform`] as bytes, for the patch's writes (their words are the uniform's words).
pub fn patch_uniform_bytes(ind: &PatchCommand, writes: &[PatchWrite]) -> Vec<u8> {
    let mut b = vec![0u8; PATCH_UNIFORM_BYTES];
    let head = [ind.offset as u32 >> 2, u32::from(ind.indexed), ind.index_size, ind.draw_id, ind.count_word, ind.n_max, ind.inst_max, ind.index_base];
    for (i, w) in head.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    for (i, w) in writes.iter().enumerate() {
        b[32 + i * 4..32 + i * 4 + 4].copy_from_slice(&w.word.to_le_bytes());
    }
    b
}

/// WGSL primitive count function name for a draw mode (see `PRIM_FNS`) (TS `primFn`).
#[allow(dead_code)]
pub fn prim_fn(mode: &str) -> String {
    format!("_pr_{mode}")
}

/// Polygon mode of quads / quad strips / polygons in a rewrite key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RewritePolygon {
    Fill,
    Line,
    Point,
    /// Polygon mode LINE / POINT kept on the triangles (compatibility triangles with edge flags, quads, quad strips,
    /// polygons): the polygons' triangles as for `Fill`, then (after the whole list) one mask per triangle, as
    /// `rewrite::draw_masked_polygons` writes them (bits 0-2: its edges from corner k to k + 1 that are polygon
    /// boundary edges with their edge flag set; bits 3-5: its corners drawn as polygon vertices). The list is drawn as
    /// edge-masked triangles, so the polygon mode keeps the polygons' facing, culling and polygon offset slope.
    Masked,
}

impl RewritePolygon {
    pub fn as_str(self) -> &'static str {
        match self {
            RewritePolygon::Fill => "fill",
            RewritePolygon::Line => "line",
            RewritePolygon::Point => "point",
            RewritePolygon::Masked => "masked",
        }
    }
}

/// What the index rewrite pass turns a draw into (see `rewrite_module`) (TS `RewriteKey`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RewriteKey {
    /// GL mode name: points, lines, line_strip, line_loop, triangles, triangle_strip, triangle_fan, the adjacency
    /// modes, quads, quad_strip, polygon.
    pub mode: &'static str,
    /// Index size in bytes; 0: non-indexed (positions first + i).
    pub isz: u32,
    /// Primitive restart applies (indexed draws).
    pub restart: bool,
    /// Adjacency modes kept as adjacency lists (a geometry shader consumes them); otherwise their non-adjacent
    /// vertices.
    pub gs_adjacency: bool,
    /// Polygon mode of quads / quad strips / polygons.
    pub polygon: RewritePolygon,
    /// GL_LAST_VERTEX_CONVENTION: list triangles end with the provoking vertex (else they start with it).
    pub provoking_last: bool,
    /// Compatibility edge flags of quads / quad strips / polygons in polygon mode LINE / POINT (binding 6: the edge
    /// flag array's buffer, bytes at q0 + vertex * q1): an edge (or, for POINT, a vertex) is drawn when the flag of
    /// the vertex starting it is set.
    pub edge_flags: bool,
}

impl RewriteKey {
    /// The `JSON.stringify` of the TS key (the pipeline cache key of the rewrite pass).
    pub fn json(&self) -> String {
        let mut s = format!(
            "{{\"mode\":\"{}\",\"isz\":{},\"restart\":{},\"gsAdjacency\":{},\"polygon\":\"{}\",\"provokingLast\":{}",
            self.mode,
            self.isz,
            self.restart,
            self.gs_adjacency,
            self.polygon.as_str(),
            self.provoking_last
        );
        if self.edge_flags {
            s.push_str(",\"edgeFlags\":true");
        }
        s.push('}');
        s
    }
}

/// List mode the rewrite produces (TS `rewriteOutMode`).
pub fn rewrite_out_mode(k: &RewriteKey) -> &'static str {
    match k.mode {
        "points" => "points",
        "lines" | "line_strip" | "line_loop" => "lines",
        "lines_adjacency" | "line_strip_adjacency" => {
            if k.gs_adjacency {
                "lines_adjacency"
            } else {
                "lines"
            }
        }
        "triangles_adjacency" | "triangle_strip_adjacency" => {
            if k.gs_adjacency {
                "triangles_adjacency"
            } else {
                "triangles"
            }
        }
        "quads" | "quad_strip" | "polygon" => match k.polygon {
            RewritePolygon::Fill | RewritePolygon::Masked => "triangles",
            RewritePolygon::Line => "lines",
            RewritePolygon::Point => "points",
        },
        _ => "triangles",
    }
}

/// Largest number of output indices per input element (TS `rewriteMaxPerElement`).
pub fn rewrite_max_per_element(k: &RewriteKey) -> u32 {
    let line = k.polygon == RewritePolygon::Line;
    let point = k.polygon == RewritePolygon::Point;
    if k.polygon == RewritePolygon::Masked {
        // (Three indices and one mask per triangle: quads 8 words per 4 elements, quad strips 8 per 2, polygons at most
        // 4 per element, triangles 4 per 3.)
        match k.mode {
            "quads" => return 2,
            "quad_strip" | "polygon" => return 4,
            _ => {}
        }
    }
    match k.mode {
        "quads" => {
            if line {
                2
            } else if point {
                1
            } else {
                2
            }
        }
        "quad_strip" => {
            if line {
                4
            } else if point {
                2
            } else {
                3
            }
        }
        "polygon" => {
            if line {
                4
            } else {
                3
            }
        }
        m if m.ends_with("adjacency") => {
            if k.gs_adjacency {
                6
            } else {
                3
            }
        }
        m => {
            if m == "line_loop" {
                4
            } else {
                3
            }
        }
    }
}

/// Bytes of the rewrite parameter uniform: the patch header, then (restart value, capacity in indices).
pub const REWRITE_UNIFORM_BYTES: usize = 48;

/// [`RewritePolygon::Masked`]: the triangles of a polygon with the corner positions `corners` and provoking corner
/// `prov`, each with its edge / corner mask (`putm`), in the order and with the masks of `rewrite::draw_masked_polygons`
/// (`decompose_legacy_edges` on the CPU).
fn masked_triangles(corners: &[&str], prov: usize, pl: bool) -> String {
    let m = corners.len();
    let fl = |q: &str| format!("bit(fl({q}))");
    let mut out: Vec<String> = Vec::new();
    if pl {
        // Triangles (q_t, q_t+1, q_m-1), the corners rotated so that the provoking one is last.
        let q: Vec<&str> = (0..m).map(|j| corners[(prov + 1 + j) % m]).collect();
        for t in 0..m - 2 {
            let last = t + 3 == m;
            let e0 = fl(q[t]);
            let e1 = if last { fl(q[m - 2]) } else { "0u".into() };
            let e2 = if t == 0 { fl(q[m - 1]) } else { "0u".into() };
            let e5 = if last { fl(q[m - 1]) } else { "0u".into() };
            out.push(format!(
                "putm(w, c, {}, {}, {}, ({e0}) | (({e1}) << 1u) | (({e2}) << 2u) | (({e0}) << 3u) | (({e1}) << 4u) | (({e5}) << 5u));",
                q[t],
                q[t + 1],
                q[m - 1]
            ));
        }
    } else {
        // Triangles (q_0, q_t, q_t+1), the corners rotated so that the provoking one is first.
        let q: Vec<&str> = (0..m).map(|j| corners[(prov + j) % m]).collect();
        for t in 1..m - 1 {
            let e0 = if t == 1 { fl(q[0]) } else { "0u".into() };
            let e1 = fl(q[t]);
            let e2 = if t + 2 == m { fl(q[t + 1]) } else { "0u".into() };
            out.push(format!("{{ let e = ({e0}) | (({e1}) << 1u) | (({e2}) << 2u); putm(w, c, {}, {}, {}, e | (e << 3u)); }}", q[0], q[t], q[t + 1]));
        }
    }
    out.join(" ")
}

/// `put(w, c, q);` for each corner position.
fn put(pos: &[&str]) -> String {
    pos.iter().map(|q| format!("put(w, c, {q});")).collect::<Vec<_>>().join(" ")
}

/// Single-workgroup compute module rewriting an indirect draw (command read on the GPU, as for patches) into an
/// index list of `rewrite_out_mode`: GL primitive restart, adjacency primitives without a geometry shader, quads,
/// quad strips and polygons. 256 threads each take a contiguous range of elements; a primitive belongs to the
/// element where it completes (constant lookahead for the few modes that need the segment length). Pass 1 counts
/// each range's indices, a workgroup prefix sum places them, pass 2 writes them (u32 values of the index buffer, or
/// first + position). Thread 0 writes the derived command (count, instances, first index 0, base vertex, base
/// instance) for an indexed draw of the list (TS `rewriteModule`). `Err`: a mode the rewrite does not handle.
pub fn rewrite_module(k: &RewriteKey) -> Result<String, String> {
    rewrite_module_text(k).map(|wgsl| gl_shader::tag_wgsl!("compute pass that rewrites an indirect draw, whose command exists only on the GPU, into an index list \
         for the primitive modes WebGPU lacks (primitive restart, adjacency without a geometry shader, quads, \
         quad strips, polygons) and the indirect command that draws it.", wgsl))
}

fn rewrite_module_text(k: &RewriteKey) -> Result<String, String> {
    let mut l: Vec<String> = [
        "struct _P { o: u32, indexed: u32, isz: u32, drawId: u32, cw: u32, nMax: u32, instMax: u32, ibase: u32, rv: u32, cap: u32, q0: u32, q1: u32 }",
        "@group(0) @binding(0) var<storage, read> cmd: array<u32>;",
        "@group(0) @binding(1) var<storage, read> cnt: array<u32>;",
        "@group(0) @binding(2) var<uniform> p: _P;",
        "@group(0) @binding(3) var<storage, read> ib: array<u32>;",
        "@group(0) @binding(4) var<storage, read_write> outIdx: array<u32>;",
        "@group(0) @binding(5) var<storage, read_write> outCmd: array<u32>;",
        "var<workgroup> wlast: array<u32, 256>;",
        "var<workgroup> wsum: array<u32, 256>;",
        "var<private> n: u32;",
        "var<private> ioff: u32;",
        "var<private> first: u32;",
        "var<private> bvx: u32;",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let fill = k.polygon == RewritePolygon::Fill;
    let masked = k.polygon == RewritePolygon::Masked && matches!(k.mode, "triangles" | "quads" | "quad_strip" | "polygon");
    // (Edge flags apply to independent triangles, quads and polygons, not quad strips: GL 4.6 compatibility 10.1.17.)
    let ef = k.edge_flags && !fill && k.mode != "quad_strip";
    // (Masked: the masks follow the list; the mask of the triangle at index c is word `mbase + c / 3`, mbase being the
    // list's length, known in the writing pass.)
    l.push("var<private> mbase: u32;".into());
    if ef {
        l.push("@group(0) @binding(6) var<storage, read> ef: array<u32>;".into());
    }
    // Raw element value at position i.
    let elem = match k.isz {
        4 => "return ib[(ioff >> 2u) + i];",
        2 => "let a = ioff + i * 2u;\n  return (ib[a >> 2u] >> ((a & 2u) * 8u)) & 0xffffu;",
        1 => "let a = ioff + i;\n  return (ib[a >> 2u] >> ((a & 3u) * 8u)) & 0xffu;",
        _ => "return first + i;",
    };
    l.push(format!("fn elem(i: u32) -> u32 {{\n  {elem}\n}}"));
    l.push(format!("fn isR(i: u32) -> bool {{ return {}; }}", if k.restart && k.isz != 0 { "elem(i) == p.rv" } else { "false" }));
    // Position i exists in the current segment.
    l.push("fn ok(i: u32) -> bool { return i < n && !isR(i); }".into());
    l.push("fn put(w: bool, c: ptr<function, u32>, pos: u32) {\n  if (w && *c < p.cap) { outIdx[*c] = elem(pos); }\n  *c = *c + 1u;\n}".into());
    // Edge flag of the vertex at position `pos` (edge flags off: every edge is a boundary edge).
    if ef {
        l.push("fn efl(pos: u32) -> bool {\n  let a = p.q0 + (elem(pos) + bvx) * p.q1;\n  return ((ef[a >> 2u] >> ((a & 3u) * 8u)) & 0xffu) != 0u;\n}".into());
    }
    let e = |q: &str, code: String| if ef { format!("if (efl({q})) {{ {code} }}") } else { code };
    if masked {
        l.push(format!("fn fl(pos: u32) -> bool {{ {} }}", if ef { "return efl(pos);" } else { "_ = pos; return true;" }));
        l.push("fn bit(x: bool) -> u32 { return select(0u, 1u, x); }".into());
        // The GL primitives (triangles, quads, polygons) begun so far: `np` counts them per thread (its range's, then
        // from the workgroup prefix of the ranges before it), so that each triangle's mask word carries the primitive
        // it belongs to from bit 6 on (gl_PrimitiveID: `PullConfig::prim_words`; polygons split by restart included).
        l.push("var<workgroup> wprim: array<u32, 256>;".into());
        l.push("var<private> np: u32;".into());
        l.push("fn newp() { np = np + 1u; }".into());
        l.push(
            format!("fn putm(w: bool, c: ptr<function, u32>, a: u32, b: u32, d: u32, m: u32) {{\n  if (w && *c + 3u <= p.cap) {{ outIdx[*c] = elem(a); outIdx[*c + 1u] = elem(b); outIdx[*c + 2u] = elem(d); }}\n  if (w && mbase + *c / 3u < p.cap) {{ outIdx[mbase + *c / 3u] = m | ((np - 1u) << {}u); }}\n  *c = *c + 3u;\n}}", gl_shader::pulling::PRIM_WORD_SHIFT),
        );
    }
    let pl = k.provoking_last;
    // Polygon with corner positions `corners` and provoking corner `prov`, emitted per the polygon mode.
    let poly = |corners: &[&str], prov: usize| -> String {
        let m = corners.len();
        match k.polygon {
            RewritePolygon::Point => corners.iter().map(|&q| e(q, put(&[q]))).collect::<Vec<_>>().join(" "),
            RewritePolygon::Line => corners.iter().enumerate().map(|(j, &q)| e(q, put(&[q, corners[(j + 1) % m]]))).collect::<Vec<_>>().join(" "),
            RewritePolygon::Masked => masked_triangles(corners, prov, pl),
            RewritePolygon::Fill => {
                let mut out: Vec<&str> = Vec::new();
                if pl {
                    let q: Vec<&str> = (0..m).map(|j| corners[(prov + 1 + j) % m]).collect();
                    let mut t = 0;
                    while t + 2 < m {
                        out.extend([q[t], q[t + 1], q[m - 1]]);
                        t += 1;
                    }
                } else {
                    let q: Vec<&str> = (0..m).map(|j| corners[(prov + j) % m]).collect();
                    let mut t = 1;
                    while t + 1 < m {
                        out.extend([q[0], q[t], q[t + 1]]);
                        t += 1;
                    }
                }
                put(&out)
            }
        }
    };
    let body: String = match k.mode {
        "points" => put(&["i"]),
        "lines" => format!("if ((j & 1u) == 1u) {{ {} }}", put(&["i - 1u", "i"])),
        "line_strip" => format!("if (j >= 1u) {{ {} }}", put(&["i - 1u", "i"])),
        "line_loop" => format!("if (j >= 1u) {{ {} if (!ok(i + 1u)) {{ {} }} }}", put(&["i - 1u", "i"]), put(&["i", "s"])),
        "triangles" if masked => format!("if (j % 3u == 2u) {{ newp(); {} }}", masked_triangles(&["i - 2u", "i - 1u", "i"], if pl { 2 } else { 0 }, pl)),
        "triangles" => format!("if (j % 3u == 2u) {{ {} }}", put(&["i - 2u", "i - 1u", "i"])),
        "triangle_strip" => format!(
            "if (j >= 2u) {{ if (((j - 2u) & 1u) == 0u) {{ {} }} else {{ {} }} }}",
            put(&["i - 2u", "i - 1u", "i"]),
            if pl { put(&["i - 1u", "i - 2u", "i"]) } else { put(&["i - 2u", "i", "i - 1u"]) }
        ),
        "triangle_fan" => format!("if (j >= 2u) {{ {} }}", if pl { put(&["s", "i - 1u", "i"]) } else { put(&["i - 1u", "i", "s"]) }),
        "lines_adjacency" => format!(
            "if (j % 4u == 3u) {{ {} }}",
            if k.gs_adjacency { put(&["i - 3u", "i - 2u", "i - 1u", "i"]) } else { put(&["i - 2u", "i - 1u"]) }
        ),
        "line_strip_adjacency" => format!(
            "if (j >= 3u) {{ {} }}",
            if k.gs_adjacency { put(&["i - 3u", "i - 2u", "i - 1u", "i"]) } else { put(&["i - 2u", "i - 1u"]) }
        ),
        "triangles_adjacency" => format!(
            "if (j % 6u == 5u) {{ {} }}",
            if k.gs_adjacency { put(&["i - 5u", "i - 4u", "i - 3u", "i - 2u", "i - 1u", "i"]) } else { put(&["i - 5u", "i - 3u", "i - 1u"]) }
        ),
        "triangle_strip_adjacency" => {
            // Triangle q (q = j / 2) starts at the element with j = 2q; it exists when the 5 next positions do, and
            // is the last one unless 2 more follow (GL 4.6 table 10.1; GS input order as in geometryEntry).
            let sel: &[usize] = if k.gs_adjacency { &[0, 1, 2, 3, 4, 5] } else { &[0, 2, 4] };
            let items: Vec<String> = sel.iter().map(|x| format!("s + v[{x}]")).collect();
            let refs: Vec<&str> = items.iter().map(String::as_str).collect();
            let rot = if k.gs_adjacency && !pl {
                "\n      // First-vertex convention: the provoking vertex (2q) is input vertex 0 (geometryEntry).\n      v = array<u32, 6>(v[2], v[3], v[4], v[5], v[0], v[1]);"
            } else {
                ""
            };
            format!(
                "if ((j & 1u) == 0u && ok(i + 1u) && ok(i + 2u) && ok(i + 3u) && ok(i + 4u) && ok(i + 5u)) {{
    let q = j / 2u;
    let last = !(ok(i + 6u) && ok(i + 7u));
    var v: array<u32, 6>;
    if (q == 0u && last) {{ v = array<u32, 6>(0u, 1u, 2u, 5u, 4u, 3u); }}
    else if (q == 0u) {{ v = array<u32, 6>(0u, 1u, 2u, 6u, 4u, 3u); }}
    else if ((q & 1u) == 1u) {{ v = array<u32, 6>(2u * q + 2u, 2u * q - 2u, 2u * q, 2u * q + 3u, 2u * q + 4u, select(2u * q + 6u, 2u * q + 5u, last));{rot} }}
    else {{ v = array<u32, 6>(2u * q, 2u * q - 2u, 2u * q + 2u, select(2u * q + 6u, 2u * q + 5u, last), 2u * q + 4u, 2u * q + 3u); }}
    {}
  }}",
                put(&refs)
            )
        }
        "quads" => format!("if (j % 4u == 3u) {{ {}{} }}", if masked { "newp(); " } else { "" }, poly(&["i - 3u", "i - 2u", "i - 1u", "i"], if pl { 3 } else { 0 })),
        "quad_strip" => format!("if (j >= 3u && (j & 1u) == 1u) {{ {}{} }}", if masked { "newp(); " } else { "" }, poly(&["i - 3u", "i - 2u", "i", "i - 1u"], if pl { 2 } else { 0 })),
        "polygon" => {
            // One polygon per segment (at least 3 vertices): fan triangles, boundary edges or vertices.
            let big = "(j >= 2u || (j == 1u && ok(i + 1u)) || (j == 0u && ok(i + 1u) && ok(i + 2u)))";
            match k.polygon {
                RewritePolygon::Fill => format!("if (j >= 2u) {{ {} }}", if pl { put(&["i - 1u", "i", "s"]) } else { put(&["s", "i - 1u", "i"]) }),
                // (Fan triangles as for Fill; the segment's last element closes the polygon. The masks as
                // `masked_triangles` makes them for m corners with the provoking corner 0.)
                // (The polygon begins with its first triangle, j = 2.)
                RewritePolygon::Masked => format!(
                    "if (j >= 2u) {{ if (j == 2u) {{ newp(); }} let last = !ok(i + 1u); {} }}",
                    if pl {
                        "let e0 = bit(fl(i - 1u)); let e1 = bit(last && fl(i)); let e2 = bit(j == 2u && fl(s)); let e5 = bit(last && fl(s)); putm(w, c, i - 1u, i, s, e0 | (e1 << 1u) | (e2 << 2u) | (e0 << 3u) | (e1 << 4u) | (e5 << 5u));"
                    } else {
                        "let e = bit(j == 2u && fl(s)) | (bit(fl(i - 1u)) << 1u) | (bit(last && fl(i)) << 2u); putm(w, c, s, i - 1u, i, e | (e << 3u));"
                    }
                ),
                RewritePolygon::Point => format!("if {big} {{ {} }}", e("i", put(&["i"]))),
                RewritePolygon::Line => format!(
                    "if {big} {{ if (j >= 1u) {{ {} }} if (!ok(i + 1u)) {{ {} }} }}",
                    e("i - 1u", put(&["i - 1u", "i"])),
                    e("i", put(&["i", "s"]))
                ),
            }
        }
        other => return Err(format!("internal: rewrite of mode {other}")),
    };
    l.push(format!("fn visit(i: u32, j: u32, s: u32, w: bool, c: ptr<function, u32>) {{\n  {body}\n}}"));
    let main_fn = "@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  let o = p.o;
  n = cmd[o];
  var inst = cmd[o + 1u];
  var fi = 0u; var bv = 0u; var bi = 0u;
  if (p.indexed != 0u) { fi = cmd[o + 2u]; bv = cmd[o + 3u]; bi = cmd[o + 4u]; } else { first = cmd[o + 2u]; bi = cmd[o + 3u]; }
  bvx = select(0u, bv, p.indexed != 0u);
  if (p.cw != 0xffffffffu && p.drawId >= cnt[p.cw]) { n = 0u; inst = 0u; }
  n = min(n, p.nMax); inst = min(inst, p.instMax);
  ioff = p.ibase + fi * p.isz;
  let chunk = (n + 255u) / 256u;
  let lo = min(t * chunk, n);
  let hi = min(lo + chunk, n);
  var last = 0xffffffffu;
  for (var i = lo; i < hi; i++) { if (isR(i)) { last = i; } }
  wlast[t] = last;
  workgroupBarrier();
  var s0 = 0u;
  for (var q = 0u; q < t; q++) { if (wlast[q] != 0xffffffffu) { s0 = wlast[q] + 1u; } }
  var c = 0u;
  var s = s0;
  for (var i = lo; i < hi; i++) { if (isR(i)) { s = i + 1u; continue; } visit(i, i - s, s, false, &c); }
  wsum[t] = c;
  workgroupBarrier();
  var base = 0u;
  var total = 0u;
  for (var q = 0u; q < 256u; q++) { if (q < t) { base += wsum[q]; } total += wsum[q]; }
  c = base;
  s = s0;
  mbase = total;
  for (var i = lo; i < hi; i++) { if (isR(i)) { s = i + 1u; continue; } visit(i, i - s, s, true, &c); }
  if (t == 0u) {
    outCmd[0] = min(total, p.cap); outCmd[1] = inst; outCmd[2] = 0u;
    outCmd[3] = select(0u, bv, p.indexed != 0u); outCmd[4] = bi;
  }
}";
    if masked {
        // (The primitives of the ranges before this thread's: the first primitive of its range.)
        let main_fn = main_fn
            .replace("  wsum[t] = c;\n", "  wsum[t] = c;\n  wprim[t] = np;\n")
            .replace("  c = base;\n", "  c = base;\n  np = 0u;\n  for (var q = 0u; q < t; q++) { np += wprim[q]; }\n");
        l.push(main_fn);
    } else {
        l.push(main_fn.to_string());
    }
    Ok(l.join("\n"))
}

#[cfg(test)]
mod tests;
