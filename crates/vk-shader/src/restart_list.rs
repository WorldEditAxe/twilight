//! The list a strip, fan or list with primitive restart is made of, worked out on the GPU from indices the host cannot read (written
//! by the GPU): the passes that count the primitives of each block of indices, number them across the blocks, and write a run of
//! them as a list. The list is the one `vk-core`'s `restart::as_list` makes on the host (see `list_reference` there, which these
//! passes follow step by step).
//!
//! The indices are cut into blocks of [`LIST_BLOCK`]; a primitive belongs to the block of its first vertex. A primitive starts at a
//! position `p` of a run (the indices from a restart to the next) that starts at `rs` where `(p - rs) % m == 0` (`m`: 1 for strips
//! and fans, the vertices of a primitive for lists, 2 for triangle strips with adjacency), its vertices up to `p + span` are in the
//! run, and (fans) `p != rs`. A block knows where the runs inside it start; for the run it starts within it counts its primitives for
//! each residue of where that run started (`m` counts), and the numbering pass picks the one that holds.
//!
//! Bindings (group 0): [`LIST_PARAMS`] the parameters ([`ListParams`], read), [`LIST_INDICES`] the index buffer (a window of it:
//! read), [`LIST_SUMMARY`] the blocks' counts ([`LIST_SUMMARY_WORDS`] words each), [`LIST_BLOCKS`] each block's first primitive, the
//! start of the run it starts in and that run's first index (3 words each), [`LIST_TOTAL`] the primitives in all (word 0), and
//! [`LIST_OUT`] the list (the emit pass).

use crate::{ExtraBinding, ExtraType, PassModule, ENTRY_POINT};

/// Indices per block.
pub const LIST_BLOCK: u32 = 256;
/// Words of a block's summary: the counts by residue (32), whether a restart is in it, the start of the last run it starts, the
/// primitives of the runs that start in it, that run's first index, the block's first index, and whether a fan's triangle starts at
/// the block's first position.
pub const LIST_SUMMARY_WORDS: u32 = 40;
/// The largest residue modulus (the control points of a patch).
pub const LIST_MAX_M: u32 = 32;
pub const LIST_PARAMS: u32 = 0;
pub const LIST_INDICES: u32 = 1;
pub const LIST_SUMMARY: u32 = 2;
pub const LIST_BLOCKS: u32 = 3;
pub const LIST_TOTAL: u32 = 4;
pub const LIST_OUT: u32 = 5;

/// The topologies of a draw the passes make a list of (their numbers in [`ListParams::topology`]).
pub const LIST_TOPOLOGIES: [&str; 11] = [
    "points",
    "lines",
    "line strip",
    "triangles",
    "triangle strip",
    "triangle fan",
    "lines with adjacency",
    "line strip with adjacency",
    "triangles with adjacency",
    "triangle strip with adjacency",
    "patches",
];

/// The parameters of the passes (16 words).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListParams {
    /// The draw's indices, and those of them the index buffer holds (the others read 0).
    pub count: u32,
    pub avail: u32,
    /// The position of the draw the window of the index buffer is bound for, and the byte of the binding it is at.
    pub win_first: u32,
    pub win_byte: u32,
    /// Bytes of an index, the index that restarts (when `restart_on`).
    pub size: u32,
    pub restart: u32,
    pub restart_on: u32,
    /// A number of [`LIST_TOPOLOGIES`].
    pub topology: u32,
    /// The residue modulus and the vertices after the first a primitive spans.
    pub m: u32,
    pub span: u32,
    /// Vertices of a primitive of the list.
    pub per_out: u32,
    /// The first vertex of a primitive provokes.
    pub provoking_first: u32,
    /// The blocks of the dispatch: the first, how many.
    pub first_block: u32,
    pub blocks: u32,
    /// The primitives the emit pass writes: from `k0` to `k1`.
    pub k0: u32,
    pub k1: u32,
}

impl ListParams {
    pub fn bytes(&self) -> Vec<u8> {
        let w = [
            self.count,
            self.avail,
            self.win_first,
            self.win_byte,
            self.size,
            self.restart,
            self.restart_on,
            self.topology,
            self.m,
            self.span,
            self.per_out,
            self.provoking_first,
            self.first_block,
            self.blocks,
            self.k0,
            self.k1,
        ];
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}

/// `(m, span, vertices of a list primitive)` of the topology numbered `topology` (`patch`: control points of a patch).
pub fn list_shape(topology: u32, patch: u32) -> (u32, u32, u32) {
    match topology {
        0 => (1, 0, 1),
        1 => (2, 1, 2),
        2 => (1, 1, 2),
        3 => (3, 2, 3),
        4 => (1, 2, 3),
        5 => (1, 1, 3),
        6 => (4, 3, 4),
        7 => (1, 3, 4),
        8 => (6, 5, 6),
        9 => (2, 5, 6),
        _ => (patch.clamp(1, LIST_MAX_M), patch.clamp(1, LIST_MAX_M) - 1, patch.clamp(1, LIST_MAX_M)),
    }
}

const COMMON: &str = "struct ListParams { count: u32, avail: u32, win_first: u32, win_byte: u32, size: u32, restart: u32, restart_on: u32, topology: u32,
  m: u32, span: u32, per_out: u32, provoking_first: u32, first_block: u32, blocks: u32, k0: u32, k1: u32 }
const NONE: u32 = 0xffffffffu;
fn val(q: u32) -> u32 {
  if (q >= lp.avail) { return 0u; }
  let byte = u32(i32(lp.win_byte) + (i32(q) - i32(lp.win_first)) * i32(lp.size));
  let w = li[byte / 4u];
  if (lp.size == 4u) { return w; }
  let s = (byte & 3u) * 8u;
  if (lp.size == 2u) { return (w >> s) & 0xffffu; }
  return (w >> s) & 0xffu;
}
fn is_restart(q: u32) -> bool {
  return lp.restart_on != 0u && q < lp.count && val(q) == lp.restart;
}
// The positions `a` to `b` are in one run of the draw.
fn in_run(a: u32, b: u32) -> bool {
  if (b >= lp.count) { return false; }
  for (var t = a; t <= b; t++) {
    if (is_restart(t)) { return false; }
  }
  return true;
}
// A primitive starts at `q` of the run that starts at `rs`.
fn starts(q: u32, rs: u32) -> bool {
  let j = q - rs;
  if (lp.topology == 5u && j == 0u) { return false; }
  if (j % lp.m != 0u) { return false; }
  return in_run(q, q + lp.span);
}
";

fn bindings(names: &[(u32, &str, &str)]) -> String {
    names
        .iter()
        .map(|(b, access, decl)| format!("@group(0) @binding({b}) var<storage, {access}> {decl};\n"))
        .collect()
}

fn extras(list: &[(u32, bool)]) -> Vec<ExtraBinding> {
    list.iter().map(|&(binding, write)| ExtraBinding { binding, ty: if write { ExtraType::Storage } else { ExtraType::ReadOnlyStorage } }).collect()
}

/// The pass that counts the primitives of each block (a thread to a block).
pub fn list_count_pass() -> PassModule {
    let mut wgsl = bindings(&[
        (LIST_PARAMS, "read", "lp: ListParams"),
        (LIST_INDICES, "read", "li: array<u32>"),
        (LIST_SUMMARY, "read_write", "ls: array<u32>"),
    ]);
    wgsl.push_str(COMMON);
    wgsl.push_str(&format!(
        "@compute @workgroup_size(64)
fn {ENTRY_POINT}(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
  let local = gid.y * nwg.x * 64u + gid.x;
  if (local >= lp.blocks) {{ return; }}
  let b = lp.first_block + local;
  let bs = b * {LIST_BLOCK}u;
  let be = min(bs + {LIST_BLOCK}u, lp.count);
  let o = b * {LIST_SUMMARY_WORDS}u;
  var c: array<u32, {LIST_MAX_M}>;
  var rs = NONE;
  var suffix = 0u;
  var fbv = 0u;
  for (var q = bs; q < be; q++) {{
    if (rs == NONE) {{
      if (lp.topology == 5u && q == bs) {{
        fbv = select(0u, 1u, in_run(q, q + lp.span));
      }} else if (in_run(q, q + lp.span)) {{
        c[(q - bs) % lp.m] += 1u;
      }}
    }} else if (starts(q, rs)) {{
      suffix += 1u;
    }}
    if (is_restart(q)) {{ rs = q + 1u; }}
  }}
  for (var r = 0u; r < {LIST_MAX_M}u; r++) {{ ls[o + r] = c[r]; }}
  ls[o + 32u] = select(0u, 1u, rs != NONE);
  ls[o + 33u] = rs;
  ls[o + 34u] = suffix;
  ls[o + 35u] = select(0u, val(rs), rs != NONE && rs < lp.count);
  ls[o + 36u] = val(bs);
  ls[o + 37u] = fbv;
}}
"
    ));
    PassModule { wgsl, entry_point: ENTRY_POINT.into(), extras: extras(&[(LIST_PARAMS, false), (LIST_INDICES, false), (LIST_SUMMARY, true)]) }
}

/// The pass that numbers the primitives across the blocks (one thread): each block's first primitive, the start of the run it
/// starts in and that run's first index, and the total.
pub fn list_scan_pass() -> PassModule {
    let mut wgsl = bindings(&[
        (LIST_PARAMS, "read", "lp: ListParams"),
        (LIST_SUMMARY, "read", "ls: array<u32>"),
        (LIST_BLOCKS, "read_write", "lb: array<u32>"),
        (LIST_TOTAL, "read_write", "lt: array<u32>"),
    ]);
    wgsl.push_str(&format!(
        "struct ListParams {{ count: u32, avail: u32, win_first: u32, win_byte: u32, size: u32, restart: u32, restart_on: u32, topology: u32,
  m: u32, span: u32, per_out: u32, provoking_first: u32, first_block: u32, blocks: u32, k0: u32, k1: u32 }}
@compute @workgroup_size(1)
fn {ENTRY_POINT}() {{
  var rs = 0u;
  var hub = ls[36u];
  var k = 0u;
  for (var b = 0u; b < lp.blocks; b++) {{
    let o = b * {LIST_SUMMARY_WORDS}u;
    let bs = b * {LIST_BLOCK}u;
    lb[3u * b] = k;
    lb[3u * b + 1u] = rs;
    lb[3u * b + 2u] = hub;
    let r = (lp.m - (bs - rs) % lp.m) % lp.m;
    k += ls[o + r] + ls[o + 34u];
    if (lp.topology == 5u && ls[o + 37u] != 0u && rs != bs) {{ k += 1u; }}
    if (ls[o + 32u] != 0u) {{
      rs = ls[o + 33u];
      hub = ls[o + 35u];
    }}
  }}
  lt[0] = k;
}}
"
    ));
    PassModule { wgsl, entry_point: ENTRY_POINT.into(), extras: extras(&[(LIST_PARAMS, false), (LIST_SUMMARY, false), (LIST_BLOCKS, true), (LIST_TOTAL, true)]) }
}

/// The pass that writes the primitives `k0` to `k1` of the list (a thread to a block; the blocks without any of them return).
pub fn list_emit_pass() -> PassModule {
    let mut wgsl = bindings(&[
        (LIST_PARAMS, "read", "lp: ListParams"),
        (LIST_INDICES, "read", "li: array<u32>"),
        (LIST_BLOCKS, "read", "lb: array<u32>"),
        (LIST_TOTAL, "read", "lt: array<u32>"),
        (LIST_OUT, "read_write", "lo: array<u32>"),
    ]);
    wgsl.push_str(COMMON);
    wgsl.push_str(&format!(
        "// The positions (from the start of the run) of the vertices of triangle `i` of a strip with adjacency.
fn strip_adjacency(i: u32, last: bool) -> array<u32, 6> {{
  let e = select(2u * i + 6u, 2u * i + 5u, last);
  if (i == 0u && last) {{ return array<u32, 6>(0u, 1u, 2u, 5u, 4u, 3u); }}
  if (i == 0u) {{ return array<u32, 6>(0u, 1u, 2u, 6u, 4u, 3u); }}
  if (i % 2u == 1u) {{
    if (lp.provoking_first != 0u) {{ return array<u32, 6>(2u * i, 2u * i + 3u, 2u * i + 4u, e, 2u * i + 2u, 2u * i - 2u); }}
    return array<u32, 6>(2u * i + 2u, 2u * i - 2u, 2u * i, 2u * i + 3u, 2u * i + 4u, e);
  }}
  return array<u32, 6>(2u * i, 2u * i - 2u, 2u * i + 2u, e, 2u * i + 4u, 2u * i + 3u);
}}
fn emit(q: u32, rs: u32, hub: u32, o: u32) {{
  let pf = lp.provoking_first != 0u;
  switch lp.topology {{
    case 4u: {{
      let odd = (q - rs) % 2u == 1u;
      if (!odd) {{ lo[o] = val(q); lo[o + 1u] = val(q + 1u); lo[o + 2u] = val(q + 2u); }}
      else if (pf) {{ lo[o] = val(q); lo[o + 1u] = val(q + 2u); lo[o + 2u] = val(q + 1u); }}
      else {{ lo[o] = val(q + 1u); lo[o + 1u] = val(q); lo[o + 2u] = val(q + 2u); }}
    }}
    case 5u: {{
      if (pf) {{ lo[o] = val(q); lo[o + 1u] = val(q + 1u); lo[o + 2u] = hub; }}
      else {{ lo[o] = hub; lo[o + 1u] = val(q); lo[o + 2u] = val(q + 1u); }}
    }}
    case 9u: {{
      let i = (q - rs) / 2u;
      let last = !in_run(q + 6u, q + 7u);
      let v = strip_adjacency(i, last);
      for (var t = 0u; t < 6u; t++) {{ lo[o + t] = val(rs + v[t]); }}
    }}
    default: {{
      for (var t = 0u; t < lp.per_out; t++) {{ lo[o + t] = val(q + t); }}
    }}
  }}
}}
@compute @workgroup_size(64)
fn {ENTRY_POINT}(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {{
  let local = gid.y * nwg.x * 64u + gid.x;
  if (local >= lp.blocks) {{ return; }}
  let b = lp.first_block + local;
  let bs = b * {LIST_BLOCK}u;
  let be = min(bs + {LIST_BLOCK}u, lp.count);
  let nb = (lp.count + {LIST_BLOCK}u - 1u) / {LIST_BLOCK}u;
  var k = lb[3u * b];
  let next = select(lt[0], lb[3u * (b + 1u)], b + 1u < nb);
  if (k >= lp.k1 || next <= lp.k0) {{ return; }}
  var rs = lb[3u * b + 1u];
  var hub = lb[3u * b + 2u];
  for (var q = bs; q < be; q++) {{
    if (starts(q, rs)) {{
      if (k >= lp.k0) {{ emit(q, rs, hub, (k - lp.k0) * lp.per_out); }}
      k += 1u;
      if (k >= lp.k1) {{ return; }}
    }}
    if (is_restart(q)) {{
      rs = q + 1u;
      hub = select(0u, val(q + 1u), q + 1u < lp.count);
    }}
  }}
}}
"
    ));
    PassModule {
        wgsl,
        entry_point: ENTRY_POINT.into(),
        extras: extras(&[(LIST_PARAMS, false), (LIST_INDICES, false), (LIST_BLOCKS, false), (LIST_TOTAL, false), (LIST_OUT, true)]),
    }
}
