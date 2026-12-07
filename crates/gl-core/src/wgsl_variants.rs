//! Every WGSL text the pure generators of the draw emulations can produce, for validation with a real WGSL
//! compiler (Tint through Dawn: `gpu-dawn/tests/emulation_wgsl.rs`). Compiled for tests and under the
//! `wgsl-variants` feature.
//!
//! Only generators that are functions of plain keys are enumerated here (logic op, advanced blend, framebuffer fetch
//! snapshots, coverage copy, index rewrite, indirect patches, byte copy, the pass shaders). The variants that depend
//! on the draw state and on translated user shaders are produced by the real engine in the scenarios of the GPU test.

use std::collections::HashSet;

use gl_shader::pulling::{FaceFilter, PullConfig, PullOutput, PullPolygon, PullPrim};
use gpu::TextureFormat;

use crate::blend_advanced::advanced_blend_wgsl;
use crate::draw::indirect_patch::pull_patch_writes;
use crate::draw::types::{ColorKind, PatchWrite};
use crate::enums::*;
use crate::fb_fetch::{snapshot_wgsl, SnapshotKind};
use crate::feedback_composite::coverage_copy_wgsl;
use crate::indirect::{indirect_patch_module, rewrite_module, RewriteKey, RewritePolygon};
use crate::logicop::{logic_format, logic_op_wgsl, LogicFormat, LogicKind};
use crate::mappings::BLEND_ADVANCED_EQUATIONS;

/// A generated WGSL module and the name of the variant that produced it.
#[derive(Clone, Debug)]
pub struct WgslCase {
    pub name: String,
    pub wgsl: String,
}

const LOGIC_OPS: [(&str, u32); 16] = [
    ("clear", GL_CLEAR),
    ("and", GL_AND),
    ("and_reverse", GL_AND_REVERSE),
    ("copy", GL_COPY),
    ("and_inverted", GL_AND_INVERTED),
    ("noop", GL_NOOP),
    ("xor", GL_XOR),
    ("or", GL_OR),
    ("nor", GL_NOR),
    ("equiv", GL_EQUIV),
    ("invert", GL_INVERT),
    ("or_reverse", GL_OR_REVERSE),
    ("copy_inverted", GL_COPY_INVERTED),
    ("or_inverted", GL_OR_INVERTED),
    ("nand", GL_NAND),
    ("set", GL_SET),
];

const BLEND_NAMES: [&str; 15] = [
    "multiply", "screen", "overlay", "darken", "lighten", "colordodge", "colorburn", "hardlight", "softlight", "difference", "exclusion", "hsl_hue",
    "hsl_saturation", "hsl_color", "hsl_luminosity",
];

const SAMPLES: [u32; 3] = [1, 2, 4];

const REWRITE_MODES: [&str; 14] = [
    "points",
    "lines",
    "line_strip",
    "line_loop",
    "triangles",
    "triangle_strip",
    "triangle_fan",
    "lines_adjacency",
    "line_strip_adjacency",
    "triangles_adjacency",
    "triangle_strip_adjacency",
    "quads",
    "quad_strip",
    "polygon",
];

const PRIM_MODES: [&str; 11] = [
    "points",
    "lines",
    "line_strip",
    "line_loop",
    "triangles",
    "triangle_strip",
    "triangle_fan",
    "lines_adjacency",
    "line_strip_adjacency",
    "triangles_adjacency",
    "triangle_strip_adjacency",
];

fn logic_formats() -> Vec<(String, LogicFormat)> {
    let mut seen: HashSet<(u8, [u32; 4])> = HashSet::new();
    let mut v = Vec::new();
    for &f in TextureFormat::ALL {
        if let Some(lf) = logic_format(f) {
            let k = (lf.kind as u8, lf.bits);
            if seen.insert(k) {
                v.push((f.as_str().to_string(), lf));
            }
        }
    }
    v
}

fn pw(dst: u32, word: u32, expr: &str) -> PatchWrite {
    PatchWrite { dst, word, expr: expr.to_string() }
}

fn dispatch_writes(dst: u32, threads: &str) -> Vec<PatchWrite> {
    crate::draw::geometry::dispatch_writes(dst, threads)
}

/// Every WGSL module the pure emulation generators can produce, with unique names.
pub fn all_emulation_wgsl() -> Vec<WgslCase> {
    let mut v: Vec<WgslCase> = Vec::new();
    let mut add = |name: String, wgsl: String| v.push(WgslCase { name, wgsl });

    // Logic op composites.
    for (fname, lf) in logic_formats() {
        for (oname, op) in LOGIC_OPS {
            for s in SAMPLES {
                add(format!("logicop/{oname}/{fname}/s{s}"), logic_op_wgsl(op, lf, s));
            }
        }
    }
    let _ = LogicKind::Unorm;

    // Advanced blending composites.
    for (i, &eq) in BLEND_ADVANCED_EQUATIONS.iter().enumerate() {
        for f in [TextureFormat::Rgba8Unorm, TextureFormat::Rgba16Float, TextureFormat::Rgba32Float] {
            for s in SAMPLES {
                if let Some(w) = advanced_blend_wgsl(eq, f, s, GL_UNCORRELATED_NV, true) {
                    add(format!("blend_advanced/{}/{}/s{s}", BLEND_NAMES[i], f.as_str()), w);
                }
            }
        }
    }

    // Framebuffer fetch snapshots and coverage copies.
    for (kname, k) in [
        ("float", SnapshotKind::Float),
        ("sint", SnapshotKind::Sint),
        ("uint", SnapshotKind::Uint),
        ("depth", SnapshotKind::Depth),
        ("stencil", SnapshotKind::Stencil),
    ] {
        for s in SAMPLES {
            add(format!("fb_fetch/snapshot/{kname}/s{s}"), snapshot_wgsl(k, s));
        }
    }
    for (kname, k) in [("float", ColorKind::Float), ("sint", ColorKind::Sint), ("uint", ColorKind::Uint)] {
        for s in SAMPLES {
            add(format!("feedback/coverage_copy/{kname}/s{s}"), coverage_copy_wgsl(k, s));
        }
    }

    // Index rewrite.
    for mode in REWRITE_MODES {
        let adj = mode.ends_with("adjacency");
        let quad = matches!(mode, "quads" | "quad_strip" | "polygon");
        for isz in [0u32, 1, 2, 4] {
            for restart in [false, true] {
                for gs_adjacency in if adj { vec![false, true] } else { vec![false] } {
                    // (Masked: compatibility polygons in polygon mode LINE / POINT with primitive restart, edge-flagged
                    // triangles included.)
                    let polygons = if quad {
                        vec![RewritePolygon::Fill, RewritePolygon::Line, RewritePolygon::Point, RewritePolygon::Masked]
                    } else if mode == "triangles" {
                        vec![RewritePolygon::Fill, RewritePolygon::Masked]
                    } else {
                        vec![RewritePolygon::Fill]
                    };
                    for polygon in polygons {
                        for provoking_last in [false, true] {
                            for edge_flags in if polygon != RewritePolygon::Fill { vec![false, true] } else { vec![false] } {
                                let key = RewriteKey { mode, isz, restart, gs_adjacency, polygon, provoking_last, edge_flags };
                                match rewrite_module(&key) {
                                    Ok(w) => add(format!("rewrite/{}", key.json()), w),
                                    Err(e) => add(format!("rewrite/{}/ERROR", key.json()), format!("// generator error: {e}")),
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // GPU decomposition of compatibility polygons drawn in polygon mode LINE / POINT into edge-masked triangles.
    for (mname, mode) in [("triangles", GL_TRIANGLES), ("quads", GL_QUADS), ("quad_strip", GL_QUAD_STRIP), ("polygon", GL_POLYGON)] {
        for isz in [0u32, 1, 2, 4] {
            for provoking_last in [false, true] {
                for ef in [false, true] {
                    add(
                        format!("masked_polygons/{mname}/isz{isz}/{}{}", if provoking_last { "last" } else { "first" }, if ef { "/edge_flags" } else { "" }),
                        crate::draw::rewrite::masked_polygons_module(mode, isz, provoking_last, ef),
                    );
                }
            }
        }
    }

    // Indirect patches: the write sets of the call sites with every primitive mode.
    add("indirect_patch/plain".into(), indirect_patch_module(&[pw(0, 3, "n"), pw(1, 0, "inst")], 2));
    add(
        "indirect_patch/base_vertex".into(),
        indirect_patch_module(&[pw(0, 0, "bitcast<u32>(bv)"), pw(0, 1, "bi"), pw(0, 2, "first"), pw(0, 3, "ioff"), pw(0, 4, "fi")], 1),
    );
    add("indirect_patch/dispatch".into(), indirect_patch_module(&dispatch_writes(1, "n * inst"), 2));
    for m in PRIM_MODES {
        let pr = format!("_pr_{m}(n)");
        // Geometry shader draws (GsDrawMode).
        let tot = format!("({pr} * 3u * inst)");
        let mut w = vec![pw(0, 4, "n"), pw(0, 5, &pr), pw(0, 6, "inst"), pw(0, 7, &tot)];
        w.extend(dispatch_writes(1, &tot));
        w.extend([pw(2, 0, &format!("{tot} * 6u")), pw(2, 1, "1u"), pw(2, 2, "0u"), pw(2, 3, "0u"), pw(2, 4, "0u")]);
        add(format!("indirect_patch/gs/{m}"), indirect_patch_module(&w, 3));
        let mut w2 = w.clone();
        w2.push(pw(3, 0, &tot));
        add(format!("indirect_patch/gs_invocations/{m}"), indirect_patch_module(&w2, 4));
        // Tessellation: patches per draw.
        add(
            format!("indirect_patch/prim_count/{m}"),
            indirect_patch_module(&[pw(0, 0, &pr), pw(0, 1, &format!("{pr} * inst")), pw(1, 0, &format!("{pr} * 2u"))], 2),
        );
    }
    for pv in [3u32, 4, 16, 32] {
        add(
            format!("indirect_patch/tess/{pv}"),
            indirect_patch_module(
                &[
                    pw(0, 9, &format!("n / {pv}u")),
                    pw(0, 10, "inst"),
                    pw(0, 16, &format!("n / {pv}u * inst")),
                    pw(0, 17, "n"),
                    pw(1, 0, &format!("n / {pv}u * 12u")),
                    pw(1, 1, "inst"),
                    pw(1, 2, "0u"),
                    pw(1, 3, "0u"),
                    pw(2, 0, &format!("_groups_x(n / {pv}u * inst)")),
                ],
                3,
            ),
        );
    }

    // Pulled draws: every primitive / polygon / output / flag combination of the patch writes.
    let prims = [
        PullPrim::Points,
        PullPrim::Lines,
        PullPrim::LineStrip,
        PullPrim::LineLoop,
        PullPrim::Triangles,
        PullPrim::TriangleStrip,
        PullPrim::TriangleFan,
    ];
    let polys = [PullPolygon::Fill, PullPolygon::Line, PullPolygon::Point];
    let outs = [PullOutput::Triangles, PullOutput::Lines, PullOutput::Points, PullOutput::WideLines, PullOutput::PointQuads];
    for prim in prims {
        for polygon in polys {
            for output in outs {
                for flags in 0..8u32 {
                    let cfg = PullConfig {
                        prim,
                        polygon,
                        output,
                        cull: flags & 1 != 0,
                        face_filter: if flags & 2 != 0 { Some(FaceFilter { front: true, back: false, ccw: true }) } else { None },
                        edge_mask: flags & 4 != 0,
                        ..PullConfig::default()
                    };
                    for capture in [false, true] {
                        let w = pull_patch_writes(&cfg, 256, 0, capture);
                        let nd = if capture { 3 } else { 2 };
                        add(
                            format!("indirect_patch/pull/{}/{}/{}/f{flags}{}", prim.as_str(), polygon.as_str(), output.as_str(), if capture { "/capture" } else { "" }),
                            indirect_patch_module(&w, nd),
                        );
                    }
                }
            }
        }
    }

    // The byte copy and the pass shaders.
    add("bytecopy".into(), crate::buffers::bytecopy::wgsl());
    for (n, w) in crate::passes::all_wgsl() {
        add(format!("passes/{n}"), w);
    }
    v
}

#[cfg(test)]
mod provenance_tests {
    /// Every module the generators can produce starts with its provenance header (see `gl_shader::provenance`).
    #[test]
    fn every_enumerated_module_is_tagged() {
        let all = super::all_emulation_wgsl();
        assert!(all.len() > 100, "{}", all.len());
        for c in &all {
            assert!(gl_shader::provenance::is_tagged(&c.wgsl), "{} starts with: {}", c.name, c.wgsl.lines().next().unwrap_or(""));
            let head: Vec<&str> = c.wgsl.lines().take_while(|l| l.starts_with("//")).collect();
            assert!(head.iter().any(|l| l.starts_with("// Generator: gl_core::")), "{}: {head:?}", c.name);
            assert!(head.iter().any(|l| l.starts_with("// Source:    crates/gl-core/")), "{}: {head:?}", c.name);
            assert!(head.iter().any(|l| l.starts_with("// Purpose:   ")), "{}: {head:?}", c.name);
        }
    }
}
