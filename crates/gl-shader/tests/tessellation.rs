//! Port of the GPU-free expectations of `test/tess-d3d11.test.ts` plus pulling counts
//! (`src/glsl/pulling/config.ts`).
use gl_shader::pulling::*;
use gl_shader::tessellation::*;
use gl_shader::translator::stage_types::{TessDomain, TessSpacing};

#[test]
fn fractional_odd_edges_are_n_minus_2_equal_segments_and_two_shorter_ones() {
    let r = tessellate_ref(TessDomain::Quads, TessSpacing::FractionalOdd, &[3.5; 4], &[3.5; 2]);
    // The u == 0 edge: v coordinates of its points.
    let mut vs: Vec<f64> = r.points.iter().filter(|p| p[0] == 0).map(|p| p[1] as f64 / 65536.0).collect();
    vs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let seg: Vec<String> = vs.windows(2).map(|w| format!("{:.3}", w[1] - w[0])).collect();
    assert_eq!(seg.len(), 5);
    let mut distinct = seg.clone();
    distinct.sort();
    distinct.dedup();
    assert_eq!(distinct.len(), 2);
    for v in &vs {
        assert!(vs.iter().any(|x| (*x - (1.0 - v)).abs() < 1e-12), "mirror of {v}");
    }
}

#[test]
fn all_ones_levels_and_nan() {
    let r = tessellate_ref(TessDomain::Triangles, TessSpacing::Equal, &[1.0; 4], &[1.0; 2]);
    assert_eq!(r.points, vec![[0, 65536], [0, 0], [65536, 0]]);
    assert_eq!(r.prims, vec![vec![0, 1, 2]]);
    let r = tessellate_ref(TessDomain::Quads, TessSpacing::Equal, &[f64::NAN, 1.0, 1.0, 1.0], &[1.0; 2]);
    assert!(r.points.is_empty() && r.prims.is_empty());
    assert_eq!(tess_coord_ref(TessDomain::Triangles, [65536, 0]), [1.0, 0.0, 0.0]);
}

#[test]
fn pulled_counts() {
    let cfg = PullConfig { prim: PullPrim::TriangleStrip, output: PullOutput::Triangles, ..Default::default() };
    assert_eq!(primitive_count(&cfg, 6), 4);
    assert_eq!(pulled_vertex_count(&cfg, 6), 12);
    assert_eq!(pull_topology(&cfg), PullTopology::TriangleList);
    let cfg = PullConfig { prim: PullPrim::LineLoop, output: PullOutput::WideLines, ..Default::default() };
    assert_eq!(primitive_count(&cfg, 1), 0);
    assert_eq!(pulled_vertex_count(&cfg, 4), 24);
    let mut buf = vec![0u8; PULL_UNIFORM_BYTES];
    let p = PullUniformParams { first: 2, count: 3, base_vertex: -1, ..Default::default() };
    write_pull_uniform(&mut buf, 0, &p).unwrap();
    assert_eq!(&buf[..4], &2u32.to_le_bytes());
    assert_eq!(&buf[12..16], &(-1i32).to_le_bytes());
    assert!(write_pull_uniform(&mut buf[..8], 0, &p).is_err());
}
