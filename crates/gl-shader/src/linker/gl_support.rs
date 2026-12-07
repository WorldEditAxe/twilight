//! The pure GL helpers the module generators call: sample positions (`src/gl/sample-positions.ts`) and the sparse
//! residency test function (`residencyFunction` of `src/gl/sparse.ts`), plus the GL constants they use.
use super::io::LinkError;
use crate::jsnum;

/// Result of the module generators: TS `throw new Error(..)` / `new LinkError(..)` both carry only the message here.
pub type LResult<T> = Result<T, LinkError>;

impl From<crate::CompileError> for LinkError {
    fn from(e: crate::CompileError) -> LinkError {
        LinkError::new(e.message)
    }
}

pub const GL_NEVER: i64 = 0x0200;
pub const GL_LESS: i64 = 0x0201;
pub const GL_EQUAL: i64 = 0x0202;
pub const GL_LEQUAL: i64 = 0x0203;
pub const GL_GREATER: i64 = 0x0204;
pub const GL_NOTEQUAL: i64 = 0x0205;
pub const GL_GEQUAL: i64 = 0x0206;
pub const GL_ALWAYS: i64 = 0x0207;

/// Supported sample counts above 1, ascending.
pub const SUPPORTED_SAMPLE_COUNTS: [i64; 5] = [2, 4, 8, 16, 32];

/// Standard patterns in 1/16 pixel units from the pixel center.
fn pattern(count: i64) -> Vec<(f64, f64)> {
    let p: &[(f64, f64)] = match count {
        2 => &[(4.0, 4.0), (-4.0, -4.0)],
        4 => &[(-2.0, -6.0), (6.0, -2.0), (-6.0, 2.0), (2.0, 6.0)],
        8 => &[(1.0, -3.0), (-1.0, 3.0), (5.0, 1.0), (-3.0, -5.0), (-5.0, 5.0), (-7.0, -1.0), (3.0, 7.0), (7.0, -7.0)],
        16 => &[
            (1.0, 1.0), (-1.0, -3.0), (-3.0, 2.0), (4.0, -1.0), (-5.0, -2.0), (2.0, 5.0), (5.0, 3.0), (3.0, -5.0),
            (-2.0, 6.0), (0.0, -7.0), (-4.0, -6.0), (-6.0, 4.0), (-7.5, 0.0), (7.0, -4.0), (6.0, 7.0), (-7.0, -7.5),
        ],
        32 => {
            return (0..32i64)
                .map(|k| {
                    let i = (k + 15) % 32;
                    let mut rev = 0;
                    for b in 0..5 {
                        if i & (1 << b) != 0 {
                            rev |= 1 << (4 - b);
                        }
                    }
                    let r = rev ^ 16;
                    let c = |v: i64| v.clamp(1, 30);
                    ((c(i) - 16) as f64 / 2.0, (c(r) - 16) as f64 / 2.0)
                })
                .collect();
        }
        _ => &[(0.0, 0.0)],
    };
    p.to_vec()
}

/// Positions of the samples of a `count`-sample pixel in GL window coordinates within the pixel.
pub fn sample_positions(count: i64) -> Vec<(f64, f64)> {
    pattern(count).into_iter().map(|(x, y)| (0.5 + x / 16.0, 0.5 + y / 16.0)).collect()
}

/// Position of sample `index` of a `count`-sample pixel ([0.5, 0.5] when out of range).
pub fn sample_position(count: i64, index: i64) -> (f64, f64) {
    if index < 0 {
        return (0.5, 0.5);
    }
    sample_positions(count).get(index as usize).copied().unwrap_or((0.5, 0.5))
}

fn f(v: f64) -> String {
    format!("{}f", jsnum::fmt(v))
}

/// WGSL array of the sample positions (or their offsets from the pixel center with `from_center`).
pub fn sample_positions_wgsl(count: i64, from_center: bool) -> String {
    sample_array_wgsl(&sample_positions(count), from_center)
}

/// WGSL array of the given positions (or their offsets from the pixel center with `from_center`).
fn sample_array_wgsl(p: &[(f64, f64)], from_center: bool) -> String {
    let d = if from_center { 0.5 } else { 0.0 };
    let items: Vec<String> = p.iter().map(|(x, y)| format!("vec2<f32>({}, {})", f(x - d), f(y - d))).collect();
    format!("array<vec2<f32>, {}>({})", p.len(), items.join(", "))
}

/// WGSL function `_w_sofs(i, n)`: offset from the pixel center of sample i of an n-sample pixel.
pub fn sample_offset_function_wgsl() -> String {
    sample_offset_function_wgsl_for(None)
}

/// [`sample_offset_function_wgsl`] of an emulated draw: the programmed locations of its sample count replace the
/// standard pattern.
pub fn sample_offset_function_wgsl_for(emu: Option<super::types::MsEmuSample>) -> String {
    let cases: Vec<String> = SUPPORTED_SAMPLE_COUNTS
        .iter()
        .map(|n| {
            let p = match emu.and_then(|e| e.positions.filter(|_| e.count == *n).map(|t| t[..*n as usize].to_vec())) {
                Some(t) => sample_array_wgsl(&t, true),
                None => sample_positions_wgsl(*n, true),
            };
            format!("    case {n}u: {{ return {p}[i & {}u]; }}", n - 1)
        })
        .collect();
    let mut lines = vec!["fn _w_sofs(i: u32, n: f32) -> vec2<f32> {".to_string(), "  switch (u32(n)) {".to_string()];
    lines.extend(cases);
    lines.push("    default: { return vec2<f32>(0.0f); }".to_string());
    lines.push("  }".to_string());
    lines.push("}".to_string());
    lines.join("\n")
}

/// WGSL residency test of one texture binding: `fn name(level, x, y, z) -> bool` reading the residency record `buf`.
pub fn residency_function(name: &str, buf: &str) -> String {
    format!(
        "fn {name}(l: i32, x: i32, y: i32, z: i32) -> bool {{
  let nl = {buf}[0];
  if (nl == 0u) {{ return true; }}
  let lv = u32(clamp(l, 0i, i32(nl) - 1i));
  let e = 8u + 4u * lv;
  let nx = {buf}[e + 1u];
  let ny = {buf}[e + 2u];
  let nz = {buf}[e + 3u];
  let px = min(u32(max(x, 0i)) / {buf}[2], nx - 1u);
  let py = min(u32(max(y, 0i)) / {buf}[3], ny - 1u);
  let pz = min(u32(max(z, 0i)) / {buf}[4], nz - 1u);
  let b = {buf}[e] + (pz * ny + py) * nx + px;
  return (({buf}[8u + 4u * nl + (b >> 5u)] >> (b & 31u)) & 1u) != 0u;
}}"
    )
}
