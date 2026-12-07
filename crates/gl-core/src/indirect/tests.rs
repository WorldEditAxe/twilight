use super::*;

fn key(mode: &'static str, isz: u32, polygon: RewritePolygon) -> RewriteKey {
    RewriteKey { mode, isz, restart: isz > 0, gs_adjacency: false, polygon, provoking_last: true, edge_flags: false }
}

#[test]
fn patch_module_writes_destinations() {
    let w = vec![PatchWrite { dst: 0, word: 3, expr: "n".into() }, PatchWrite { dst: 1, word: 0, expr: "inst".into() }];
    let m = indirect_patch_module(&w, 2);
    assert!(m.contains("var<storage, read_write> d1: array<u32>;"));
    assert!(m.contains("d0[p.w[0][0]] = n;"));
    assert!(m.contains("d1[p.w[0][1]] = inst;"));
    assert!(m.contains("array<vec4<u32>, 16>"));
}

#[test]
fn patch_uniform_layout() {
    let u = patch_uniform(&PatchCommand { offset: 20, indexed: true, index_size: 2, draw_id: 3, count_word: 0xffff_ffff, n_max: 9, inst_max: 8, index_base: 0 }, &[7, 8]);
    assert_eq!(u.len() * 4, PATCH_UNIFORM_BYTES);
    assert_eq!(&u[..10], &[5, 1, 2, 3, 0xffff_ffff, 9, 8, 0, 7, 8]);
}

#[test]
fn rewrite_keys_and_modules() {
    let k = key("quads", 2, RewritePolygon::Line);
    assert_eq!(k.json(), "{\"mode\":\"quads\",\"isz\":2,\"restart\":true,\"gsAdjacency\":false,\"polygon\":\"line\",\"provokingLast\":true}");
    assert_eq!(rewrite_out_mode(&k), "lines");
    assert_eq!(rewrite_max_per_element(&k), 2);
    for mode in [
        "points", "lines", "line_strip", "line_loop", "triangles", "triangle_strip", "triangle_fan", "lines_adjacency", "line_strip_adjacency",
        "triangles_adjacency", "triangle_strip_adjacency", "quads", "quad_strip", "polygon",
    ] {
        for isz in [0, 1, 2, 4] {
            for polygon in [RewritePolygon::Fill, RewritePolygon::Line, RewritePolygon::Point, RewritePolygon::Masked] {
                let m = rewrite_module(&key(mode, isz, polygon)).unwrap();
                assert!(m.contains("fn visit("), "{mode}");
                assert_eq!(m.matches('{').count(), m.matches('}').count(), "{mode} {isz}");
            }
        }
    }
    assert!(rewrite_module(&key("bogus", 0, RewritePolygon::Fill)).is_err());
}

#[test]
fn masked_rewrite_writes_triangles_and_masks() {
    // Quads, first-vertex convention: two triangles (q0, q1, q2), (q0, q2, q3) with the masks of
    // `draw_masked_polygons` (edges 0-1, 1-2 of the first; 1-2, 2-0 of the second; corners likewise).
    let k = RewriteKey { mode: "quads", isz: 4, restart: true, gs_adjacency: false, polygon: RewritePolygon::Masked, provoking_last: false, edge_flags: true };
    assert_eq!(rewrite_out_mode(&k), "triangles");
    assert_eq!(rewrite_max_per_element(&k), 2);
    let m = rewrite_module(&k).unwrap();
    assert!(m.contains("fn putm("), "{m}");
    assert!(m.contains("mbase = total;"));
    assert!(m.contains("putm(w, c, i - 3u, i - 2u, i - 1u, e | (e << 3u));"), "{m}");
    assert!(m.contains("putm(w, c, i - 3u, i - 1u, i, e | (e << 3u));"), "{m}");
    assert!(m.contains("fn fl(pos: u32) -> bool { return efl(pos); }"));
    // Quad strips take no edge flags; polygons and edge-flagged triangles have their masked forms.
    let ks = RewriteKey { mode: "quad_strip", ..k.clone() };
    let ms = rewrite_module(&ks).unwrap();
    assert!(!ms.contains("var<storage, read> ef:"));
    assert_eq!(rewrite_max_per_element(&ks), 4);
    for mode in ["polygon", "triangles"] {
        for provoking_last in [false, true] {
            let kp = RewriteKey { mode, provoking_last, ..k.clone() };
            let mp = rewrite_module(&kp).unwrap();
            assert!(mp.contains("putm(w, c, "), "{mode}");
            assert_eq!(mp.matches('{').count(), mp.matches('}').count(), "{mode}");
        }
    }
}

#[test]
fn masked_triangle_masks_match_cpu_order() {
    // Provoking-last quads: triangles (q1, q2, q0)... rotated so that the provoking corner (3) is last.
    let t = super::masked_triangles(&["a", "b", "c", "d"], 3, true);
    assert!(t.starts_with("putm(w, c, a, b, d, "), "{t}");
    assert!(t.contains("putm(w, c, b, c, d, "), "{t}");
    // Triangles: one, every edge and corner of it boundary.
    let t3 = super::masked_triangles(&["x", "y", "z"], 0, false);
    assert_eq!(t3, "{ let e = (bit(fl(x))) | ((bit(fl(y))) << 1u) | ((bit(fl(z))) << 2u); putm(w, c, x, y, z, e | (e << 3u)); }");
}

#[test]
fn masked_rewrite_numbers_primitives() {
    // Each triangle's mask word carries its GL primitive (gl_PrimitiveID) from bit 6 on: a primitive begins at each
    // quad, and a polygon at its first triangle (j = 2), counted across the threads' ranges.
    for (mode, begin) in [("quads", "if (j % 4u == 3u) { newp(); "), ("polygon", "if (j == 2u) { newp(); }"), ("triangles", "if (j % 3u == 2u) { newp(); ")] {
        let k = RewriteKey { mode, isz: 4, restart: true, gs_adjacency: false, polygon: RewritePolygon::Masked, provoking_last: false, edge_flags: false };
        let m = rewrite_module(&k).unwrap();
        assert!(m.contains(begin), "{mode}: {m}");
        assert!(m.contains("outIdx[mbase + *c / 3u] = m | ((np - 1u) << 6u);"), "{m}");
        assert!(m.contains("wprim[t] = np;"), "{m}");
        assert!(m.contains("for (var q = 0u; q < t; q++) { np += wprim[q]; }"), "{m}");
    }
    // The plain rewrite has none of it.
    let f = rewrite_module(&key("polygon", 4, RewritePolygon::Fill)).unwrap();
    assert!(!f.contains("newp") && !f.contains("wprim"));
    // The single-pass decomposition (no restart) likewise.
    let mp = crate::draw::rewrite::masked_polygons_module(crate::enums::GL_QUADS, 4, false, false);
    assert!(mp.contains("outIdx[3u * tris + T] = mask | (P << 6u);"), "{mp}");
}
