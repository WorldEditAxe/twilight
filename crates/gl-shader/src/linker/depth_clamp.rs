//! GL_DEPTH_CLAMP on a device without WebGPU depth-clip-control (`unclippedDepth`).
//!
//! WebGPU clips every primitive against `0 <= z <= w` and offers no way to switch that off without the feature. GL
//! with GL_DEPTH_CLAMP does not clip against the near and far planes: the fragments beyond them are drawn, with their
//! depth clamped to the depth range. The emulation keeps the clip volume wide enough for the depths that matter:
//!
//! * the vertex stage (`clip_epilogue`, header flag `HDR_FLAG_DEPTH_CLAMP_EMU`) maps the final clip depth linearly,
//!   `z' = SCALE * z + OFFSET * w`, so that a window depth `u = z / w` in `[-7.5, 8.5]` (in units of the depth
//!   range) lands inside WebGPU's `[0, w]`. A linear map of `z` and `w` keeps clipping against x, y and w, the
//!   interpolation and the perspective division exact;
//! * the fragment stage (`restore_stmt`) takes the viewport-mapped depth, undoes the map, clamps it to the depth range
//!   `[lo, hi]` and writes it as `frag_depth`. The same value replaces `gl_FragCoord.z` and the depth the early tests
//!   read, so the shader sees what GL shows it. A draw without a fragment shader gets `depth_only_fragment`.
//!
//! The limits of the approach: depths beyond about eight depth ranges on either side are still clipped, and the
//! restored depth has about four bits less precision than the depth buffer's (`SCALE` is a power of two, so the
//! round trip loses only the bits that the compressed value cannot hold). The hardware polygon offset and the
//! per-sample depth of multisampled targets are replaced by the single `frag_depth` of the fragment.

use super::types::{DepthClampEmu, HDR_FLAG_DEPTH_CLAMP_EMU};
use crate::jsnum;

/// Factor of the clip depth in the vertex stage.
pub const SCALE: f64 = 0.0625;
/// Factor of the clip w: `(1 - SCALE) / 2` puts the middle of the depth range in the middle of WebGPU's.
pub const OFFSET: f64 = 0.46875;

/// A WGSL f32 literal of `x` (rounded to f32).
fn lit(x: f64) -> String {
    format!("{}f", jsnum::fmt(jsnum::fround(x)))
}

/// The vertex epilogue statement compressing the clip depth of position variable `v`, run when the draw's header has
/// `HDR_FLAG_DEPTH_CLAMP_EMU` (after the depth range, polygon offset and reversal were applied).
pub fn compress_stmt(v: &str) -> String {
    format!("  if ((_u._w_hdr.a.w & {HDR_FLAG_DEPTH_CLAMP_EMU}i) != 0i) {{ {v}.z = {}f * {v}.z + {}f * {v}.w; }}", jsnum::fmt(SCALE), jsnum::fmt(OFFSET))
}

/// The fragment statement replacing `z`, the window depth of the compressed vertex depth (`@builtin(position).z`), by
/// the depth GL would produce with GL_DEPTH_CLAMP: clamped to the depth range `[lo, hi]`.
pub fn restore_stmt(z: &str, dc: &DepthClampEmu) -> String {
    if dc.hi <= dc.lo {
        return format!("  {z} = {};", lit(dc.lo));
    }
    let (lo, span) = (lit(dc.lo), lit(dc.hi - dc.lo));
    // (One plane clipped: the depth before the clamp, outside the plane, is clipped.)
    if let Some((plane, below)) = dc.clip {
        return format!(
            "  {{ let _wzu = {lo} + {span} * ((({z} - {lo}) / {span} - {}f) / {}f); if (_wzu {} {}) {{ discard; }} }}\n  {z} = {lo} + {span} * clamp((({z} - {lo}) / {span} - {}f) / {}f, 0.0f, 1.0f);",
            jsnum::fmt(OFFSET),
            jsnum::fmt(SCALE),
            if below { "<" } else { ">" },
            lit(plane),
            jsnum::fmt(OFFSET),
            jsnum::fmt(SCALE)
        );
    }
    format!("  {z} = {lo} + {span} * clamp((({z} - {lo}) / {span} - {}f) / {}f, 0.0f, 1.0f);", jsnum::fmt(OFFSET), jsnum::fmt(SCALE))
}

/// [`restore_stmt`] without the final clamp to the depth range (the fragment-stage polygon offset is added first and
/// clamps the sum itself, see `fragment_outputs::polygon_offset_stmts_ex`); the clipped plane of
/// AMD_depth_clamp_separate still discards. An empty range gives its one depth (the offset cannot change it).
pub fn restore_unclamped_stmt(z: &str, dc: &DepthClampEmu) -> String {
    if dc.hi <= dc.lo {
        return format!("  {z} = {};", lit(dc.lo));
    }
    let (lo, span) = (lit(dc.lo), lit(dc.hi - dc.lo));
    let restored = format!("{lo} + {span} * ((({z} - {lo}) / {span} - {}f) / {}f)", jsnum::fmt(OFFSET), jsnum::fmt(SCALE));
    match dc.clip {
        Some((plane, below)) => format!("  {z} = {restored};\n  if ({z} {} {}) {{ discard; }}", if below { "<" } else { ">" }, lit(plane)),
        None => format!("  {z} = {restored};"),
    }
}

/// The fragment module of a draw without a fragment shader: it only writes the restored depth.
pub fn depth_only_fragment(dc: &DepthClampEmu) -> String {
    let wgsl = format!("@fragment\nfn main(@builtin(position) _wfc: vec4<f32>) -> @builtin(frag_depth) f32 {{\n  var _wz = _wfc.z;\n{}\n  return _wz;\n}}", restore_stmt("_wz", dc));
    crate::tag_wgsl!(
        "fragment stage of a GL_DEPTH_CLAMP draw without a fragment shader on a device without depth clip control: it only writes the depth, \
         restored from the compressed clip depth and clamped to the depth range.",
        wgsl
    )
}

/// The marker fragment module of the early fragment tests emulation with the depth restored: a constant color for the
/// samples that pass the depth and stencil tests, tested with the restored, clamped depth.
pub fn marker_fragment(dc: &DepthClampEmu) -> String {
    let wgsl = format!(
        "struct _wMarkerOut {{ @location(0) c: vec4<f32>, @builtin(frag_depth) d: f32 }}\n@fragment\nfn main(@builtin(position) _wfc: vec4<f32>) -> _wMarkerOut {{\n  var _wz = _wfc.z;\n{}\n  return _wMarkerOut(vec4<f32>(1.0f), _wz);\n}}",
        restore_stmt("_wz", dc)
    );
    crate::tag_wgsl!(
        "fragment stage of the marker pass of the early fragment tests emulation in a GL_DEPTH_CLAMP draw on a device without depth clip control: \
         writes a constant for every sample that passes the depth and stencil tests, tested with the depth restored from the compressed clip depth \
         and clamped to the depth range.",
        wgsl
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dc(lo: f64, hi: f64) -> DepthClampEmu {
        DepthClampEmu { lo, hi, write: true, clip: None }
    }

    #[test]
    fn statements() {
        assert_eq!(compress_stmt("_wp"), "  if ((_u._w_hdr.a.w & 16i) != 0i) { _wp.z = 0.0625f * _wp.z + 0.46875f * _wp.w; }");
        assert_eq!(restore_stmt("z", &dc(0.0, 1.0)), "  z = 0f + 1f * clamp(((z - 0f) / 1f - 0.46875f) / 0.0625f, 0.0f, 1.0f);");
        // An empty range: every fragment has the depth of the range.
        assert_eq!(restore_stmt("z", &dc(0.25, 0.25)), "  z = 0.25f;");
        let w = depth_only_fragment(&dc(0.0, 1.0));
        assert!(crate::provenance::is_tagged(&w), "{w}");
        assert!(w.contains("\n@fragment\nfn main(@builtin(position) _wfc: vec4<f32>) -> @builtin(frag_depth) f32 {"), "{w}");
        assert!(w.contains("var _wz = _wfc.z;") && w.contains("return _wz;"), "{w}");
        let m = marker_fragment(&dc(0.0, 1.0));
        assert!(crate::provenance::is_tagged(&m), "{m}");
        assert!(m.contains("@builtin(frag_depth) d: f32") && m.contains("return _wMarkerOut(vec4<f32>(1.0f), _wz);"), "{m}");
    }

    /// The GPU's arithmetic (f32) on the two statements: compress, viewport map, restore.
    fn round_trip(z01: f32, lo: f32, hi: f32) -> f32 {
        let (scale, offset) = (SCALE as f32, OFFSET as f32);
        // The vertex stage (w = 1), then the viewport transform of WebGPU: window depth = lo + (hi - lo) * z / w.
        let zc = scale * z01 + offset;
        let window = lo + (hi - lo) * zc;
        // The fragment stage.
        let span = hi - lo;
        lo + span * (((window - lo) / span - offset) / scale).clamp(0.0, 1.0)
    }

    #[test]
    fn restores_and_clamps() {
        for &(lo, hi) in &[(0.0f32, 1.0f32), (0.25, 0.75), (0.0, 0.5), (0.9, 1.0)] {
            let span = hi - lo;
            // Inside the range the depth comes back to within a few units of the f32 precision of the compressed value.
            for i in 0..=100 {
                let u = i as f32 / 100.0;
                let got = round_trip(u, lo, hi);
                let want = lo + span * u;
                assert!((got - want).abs() <= 2e-6, "{lo}..{hi} u={u}: {got} vs {want}");
            }
            // Beyond the planes it is the plane.
            for &u in &[-7.0f32, -1.0, -1e-3, 1.0 + 1e-3, 2.0, 8.0] {
                let got = round_trip(u, lo, hi);
                let want = if u < 0.0 { lo } else { hi };
                assert!((got - want).abs() <= 2e-6, "{lo}..{hi} u={u}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn the_compressed_range_stays_inside_webgpus() {
        // WebGPU keeps 0 <= z <= w: the compressed depth of u in [-7.5, 8.5] is inside, beyond it is not.
        let c = |u: f64| SCALE * u + OFFSET;
        assert!(c(-7.4) > 0.0 && c(8.4) < 1.0);
        assert!(c(-7.6) < 0.0 && c(8.6) > 1.0);
    }
}
