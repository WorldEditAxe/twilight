//! Every generated module goes through Tint (via Dawn). Run with `DAWN_DIR=... cargo test -p vk-shader --features dawn`;
//! the tests pass with a message when there is no Dawn adapter.
#![cfg(feature = "dawn")]

mod common;

use gpu::{GraphicsAdapter, ShaderModuleDesc};
use gpu_dawn::{DawnAdapter, DawnOptions};

/// The device the driver creates: compute passes that synchronize need `chromium_disable_uniformity_analysis`, which Dawn allows
/// with its unsafe APIs.
fn options() -> DawnOptions {
    DawnOptions { toggles_enable: vec!["allow_unsafe_apis".to_string()], ..DawnOptions::default() }
}

/// Creates `wgsl` as a shader module and returns Dawn's complaints.
fn validate(dawn: &DawnAdapter, label: &str, wgsl: &str) -> Vec<String> {
    dawn.create_shader_module(&ShaderModuleDesc { label: label.to_string(), wgsl: wgsl.to_string() });
    let f = dawn.on_submitted_work_done();
    dawn.wait(f, 60_000_000_000);
    dawn.release_future(f);
    dawn.take_errors()
}

#[test]
fn every_fixture_validates_in_tint() {
    let dawn = match DawnAdapter::new(&options()) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipped: no Dawn adapter: {e}");
            return;
        }
    };
    let mut failures = Vec::new();
    for name in common::FIXTURES {
        let wgsl = common::wgsl(name);
        let errors = validate(&dawn, name, &wgsl);
        if !errors.is_empty() {
            failures.push(format!("{name}:\n{}\n--- wgsl\n{wgsl}", errors.join("\n")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_tessellation_passes_validate_in_tint() {
    let dawn = match DawnAdapter::new(&options()) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipped: no Dawn adapter: {e}");
            return;
        }
    };
    let mut failures = Vec::new();
    for (vs, tcs, tes) in [
        ("tri.vert", "tri.tesc", "tri.tese"),
        ("tri.vert", "tri.tesc", "points.tese"),
        ("quad.vert", "quad.tesc", "quad.tese"),
        ("quad.vert", "quad.tesc", "iso.tese"),
    ] {
        let m = common::modules(vs, tcs, tes);
        let mut passes: Vec<(String, &vk_shader::PassModule)> = vk_shader::IndexKind::ALL.iter().map(|&k| (format!("cache {k:?}"), m.cache_for(k))).collect();
        passes.push(("control".into(), &m.control));
        passes.push(("eval".into(), &m.eval));
        for (what, pass) in passes {
            let errors = validate(&dawn, &what, &pass.wgsl);
            if !errors.is_empty() {
                failures.push(format!("{vs} {tcs} {tes} {what}:\n{}\n--- wgsl\n{}", errors.join("\n"), pass.wgsl));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_tessellation_geometry_passes_validate_in_tint() {
    let dawn = match DawnAdapter::new(&options()) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipped: no Dawn adapter: {e}");
            return;
        }
    };
    let mut failures = Vec::new();
    for (tcs, tes, gs) in [("tri.tesc", "tri.tese", "tri.geom"), ("tri.tesc", "points.tese", "points.geom")] {
        let (m, pass) = common::tess_geometry(tcs, tes, gs);
        for (what, wgsl) in [("capture", &m.capture.wgsl), ("geometry", &pass.wgsl)] {
            let errors = validate(&dawn, what, wgsl);
            if !errors.is_empty() {
                failures.push(format!("{tcs} {tes} {gs} {what}:\n{}\n--- wgsl\n{wgsl}", errors.join("\n")));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_mesh_and_task_passes_validate_in_tint() {
    let Ok(dawn) = DawnAdapter::new(&options()) else {
        eprintln!("skipped: no Dawn adapter");
        return;
    };
    let mut failures = Vec::new();
    for (mesh, task) in [("tri.mesh", None), ("solo.mesh", None), ("lines.mesh", None), ("plain.mesh", None), ("plain.mesh", Some("plain.task")), ("tri.mesh", Some("tri.task")), ("quads.mesh", None), ("nv.mesh", None), ("nv.mesh", Some("nv.task")), ("payload_f16.mesh", Some("payload_f16.task")), ("plain.mesh", Some("payload_atomic.task"))] {
        for (what, pass) in common::mesh_passes(mesh, task) {
            let errors = validate(&dawn, &what, &pass.wgsl);
            if !errors.is_empty() {
                failures.push(format!("{mesh} {task:?} {what}:\n{}\n--- wgsl\n{}", errors.join("\n"), pass.wgsl));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_pulled_vertex_stages_validate_in_tint() {
    use vk_shader::{IndexKind, PullPolygon, PullPrim, PulledFace};
    let dawn = match DawnAdapter::new(&options()) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipped: no Dawn adapter: {e}");
            return;
        }
    };
    let mut failures = Vec::new();
    for vs in ["tri.vert", "quad.vert", "push_ubo.vert", "matrix.vert"] {
        for prim in [PullPrim::Triangles, PullPrim::TriangleStrip, PullPrim::TriangleFan] {
            for polygon in [PullPolygon::Line, PullPolygon::Point] {
                for index in IndexKind::ALL {
                    for face in [None, Some(PulledFace { front: true, back: false, ccw: false })] {
                        let mut cfg = common::pulled_config(vs, prim, polygon, index);
                        cfg.face = face;
                        let m = common::pulled(vs, &cfg);
                        let errors = validate(&dawn, vs, &m.wgsl);
                        if !errors.is_empty() {
                            failures.push(format!("{vs} {cfg:?}:\n{}\n--- wgsl\n{}", errors.join("\n"), m.wgsl));
                        }
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_fragment_modules_that_read_the_inputs_that_did_not_fit_validate_in_tint() {
    use std::collections::HashMap;
    let Ok(dawn) = DawnAdapter::new(&options()) else {
        eprintln!("skipped: no Dawn adapter");
        return;
    };
    let mut failures = Vec::new();
    // (Every input from the records with both kinds of weights; the flat one only.)
    for (what, perspective, linear, spilled) in [("all", Some(4), Some(5), vec![0, 1, 2]), ("flat", None, None, vec![0])] {
        let (w, stage) = (common::words("spill.frag"), common::stage_of("spill.frag"));
        let info = vk_shader::analyze(&w, "main", stage).unwrap();
        let mut map = common::binding_map(&info);
        map.barycentric = Some(vk_shader::Barycentric {
            records: 3,
            perspective,
            linear,
            buffer: (1, 1),
            sampling: ("", ""),
            centroid: None,
            spilled,
            locations: vec![],
            words: vec![(0, 21), (1, 25), (2, 27)],
        });
        let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
        let errors = validate(&dawn, what, &wgsl);
        if !errors.is_empty() {
            failures.push(format!("{what}:\n{}\n--- wgsl\n{wgsl}", errors.join("\n")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_coarse_fragment_modules_validate_in_tint() {
    use std::collections::HashMap;
    let Ok(dawn) = DawnAdapter::new(&options()) else {
        eprintln!("skipped: no Dawn adapter");
        return;
    };
    let mut failures = Vec::new();
    for (name, attachment, density) in [
        ("fragment_rate.frag", Some((0, 5)), None),
        ("fragment_rate.frag", None, None),
        ("fragment_rate.vert", None, None),
        ("sample_mask_in.frag", None, None),
        ("samplemask.frag", None, None),
        ("fragment_density.frag", None, Some((0, 6))),
        ("fragment_rate.frag", Some((0, 5)), Some((0, 6))),
    ] {
        let (w, stage) = (common::words(name), common::stage_of(name));
        let info = vk_shader::analyze(&w, "main", stage).unwrap();
        let mut map = common::binding_map(&info);
        map.robust.fragment_rate = true;
        map.fsr = Some(vk_shader::FragmentRate { primitive_varying: Some(3), attachment, density });
        let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
        let errors = validate(&dawn, name, &wgsl);
        if !errors.is_empty() {
            failures.push(format!("{name}:\n{}\n--- wgsl\n{wgsl}", errors.join("\n")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_dynamic_sampler_arrays_with_reductions_validate_in_tint() {
    use std::collections::HashMap;
    let Ok(dawn) = DawnAdapter::new(&options()) else {
        eprintln!("skipped: no Dawn adapter");
        return;
    };
    let mut failures = Vec::new();
    for (minmax, cubic) in [(true, false), (false, true), (true, true)] {
        let name = "array.frag";
        let (w, stage) = (common::words(name), common::stage_of(name));
        let info = vk_shader::analyze(&w, "main", stage).unwrap();
        let mut map = common::binding_map(&info);
        map.robust.filter_minmax = minmax;
        map.robust.filter_cubic = cubic;
        let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
        let errors = validate(&dawn, name, &wgsl);
        if !errors.is_empty() {
            failures.push(format!("{name} (minmax {minmax}, cubic {cubic}):\n{}\n--- wgsl\n{wgsl}", errors.join("\n")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_once_per_fragment_modules_validate_in_tint() {
    use std::collections::HashMap;
    let Ok(dawn) = DawnAdapter::new(&options()) else {
        eprintln!("skipped: no Dawn adapter");
        return;
    };
    let mut failures = Vec::new();
    // (The last reads the mask of a coarse fragment, which takes the samples of all its pixels from the triangle's offsets.)
    for (name, coarse, offsets) in [("fragment_rate.frag", false, false), ("fragment_rate.frag", true, false), ("compare.frag", false, false), ("sample_mask_in.frag", false, false), ("sample_mask_in.frag", true, true)] {
        let (w, stage) = (common::words(name), common::stage_of(name));
        let info = vk_shader::analyze(&w, "main", stage).unwrap();
        let mut map = common::binding_map(&info);
        map.robust.ms_once = true;
        map.ms_cache = Some((map.vk_state.map_or(0, |s| s.0), vk_shader::VK_MS_BINDING));
        map.ms_tag_varying = Some(4);
        if coarse {
            map.robust.fragment_rate = true;
            map.fsr = Some(vk_shader::FragmentRate { primitive_varying: Some(3), attachment: Some((0, 5)), density: None });
        }
        if offsets {
            map.conservative = Some(6);
        }
        let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
        let errors = validate(&dawn, name, &wgsl);
        if !errors.is_empty() {
            failures.push(format!("{name}:\n{}\n--- wgsl\n{wgsl}", errors.join("\n")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_coarse_mask_after_the_depth_test_validates_in_tint() {
    use std::collections::HashMap;
    use vk_shader::{DstReads, SampleKind, TileTarget, TileTexture};
    let Ok(dawn) = DawnAdapter::new(&options()) else {
        eprintln!("skipped: no Dawn adapter");
        return;
    };
    let name = "post_depth_coverage.frag";
    let (w, stage) = (common::words(name), common::stage_of(name));
    let info = vk_shader::analyze(&w, "main", stage).unwrap();
    let mut map = common::binding_map(&info);
    map.robust.fragment_rate = true;
    map.fsr = Some(vk_shader::FragmentRate { primitive_varying: Some(3), attachment: Some((0, 5)), density: None });
    map.conservative = Some(6);
    map.dst = DstReads { post_depth: true, tile: vec![TileTexture { target: TileTarget::Depth, texture: (0, 20), kind: SampleKind::Depth }], ..Default::default() };
    let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
    let errors = validate(&dawn, name, &wgsl);
    assert!(errors.is_empty(), "{}\n--- wgsl\n{wgsl}", errors.join("\n"));
}

#[test]
fn the_coverage_to_color_modules_validate_in_tint() {
    use std::collections::HashMap;
    let Ok(dawn) = DawnAdapter::new(&options()) else {
        eprintln!("skipped: no Dawn adapter");
        return;
    };
    let mut failures = Vec::new();
    // The mask of the samples a triangle covers (the offsets to its vertices) or only the sample of the draw; an integer, a float
    // and a sample-mask-writing shader.
    for (name, offsets) in [("shading_rate.frag", false), ("shading_rate.frag", true), ("samplemask.frag", false), ("samplemask.frag", true), ("sample_mask_in.frag", true)] {
        let (w, stage) = (common::words(name), common::stage_of(name));
        let info = vk_shader::analyze(&w, "main", stage).unwrap();
        let mut map = common::binding_map(&info);
        map.coverage_to_color = true;
        map.alpha_to_coverage = true;
        map.alpha_to_one = true;
        map.coverage_in_shader = true;
        if offsets {
            map.conservative = Some(6);
        }
        let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
        let errors = validate(&dawn, name, &wgsl);
        if !errors.is_empty() {
            failures.push(format!("{name} (offsets {offsets}):\n{}\n--- wgsl\n{wgsl}", errors.join("\n")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_depth_mapping_modules_validate_in_tint() {
    use std::collections::HashMap;
    let Ok(dawn) = DawnAdapter::new(&options()) else {
        eprintln!("skipped: no Dawn adapter");
        return;
    };
    let mut failures = Vec::new();
    // A shader that reads the fragment coordinate, one that does not, and one that exports a depth of its own.
    for name in ["interp.frag", "dual.frag", "depth_late.frag"] {
        let (w, stage) = (common::words(name), common::stage_of(name));
        let info = vk_shader::analyze(&w, "main", stage).unwrap();
        let mut map = common::binding_map(&info);
        map.depth_map = true;
        let wgsl = vk_shader::generate(&w, "main", stage, &HashMap::new(), &map).unwrap().wgsl;
        let errors = validate(&dawn, name, &wgsl);
        if !errors.is_empty() {
            failures.push(format!("{name}:\n{}\n--- wgsl\n{wgsl}", errors.join("\n")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_modules_that_pool_their_tensors_validate_in_tint() {
    let Ok(dawn) = DawnAdapter::new(&options()) else { return };
    let mut failures = Vec::new();
    // Read-only and read-write pools, the arrays of tensors of a fixture among them.
    for (name, words) in [("pool of 6", common::tensors_module(6, 0)), ("pool of 16", common::tensors_module(16, 4)), ("pool of 32", common::tensors_module(32, 31)), ("tensor_ops.comp", common::words("tensor_ops.comp"))] {
        let info = vk_shader::analyze(&words, "main", vk_shader::Stage::Compute).unwrap();
        let wgsl = vk_shader::generate(&words, "main", vk_shader::Stage::Compute, &std::collections::HashMap::new(), &common::pooled_tensor_binding_map(&info)).unwrap().wgsl;
        let errors = validate(&dawn, name, &wgsl);
        if !errors.is_empty() {
            failures.push(format!("{name}:\n{}\n--- wgsl\n{wgsl}", errors.join("\n")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn a_broken_module_is_reported() {
    // The harness itself: Tint must reject this, or the test above proves nothing.
    let Ok(dawn) = DawnAdapter::new(&options()) else { return };
    assert!(!validate(&dawn, "broken", "fn vk_main() { let x: f32 = 1u; }").is_empty());
}

/// `VK_QCOM_image_processing2` on the device: the window and gather block matches, and the block matches they are made of, against a
/// model of the specification on R8 images (the CTS has no case for the window and gather forms).
mod qcom_exec {
    use super::*;
    use gpu::*;
    use std::collections::HashMap;
    use vk_shader::{analyze, generate, ResourceKind, Stage, SAMPLER_STATE_BYTES, STATE_BYTES, VK_STATE_BINDING};

    const W: i32 = 16;
    const H: i32 = 12;

    /// The word of the sampler record the shader reads the window from (see `vk-core/src/image_processing.rs`).
    fn window_word(width: u32, height: u32, max: bool) -> u32 {
        (width - 1) | (height - 1) << 6 | (max as u32) << 12 | 1 << 23
    }

    fn model(t: &[u8], r: &[u8], tc: (i32, i32), rc: (i32, i32), bs: (i32, i32), ssd: bool) -> f32 {
        let mut sum = 0.0f32;
        for y in 0..bs.1 {
            for x in 0..bs.0 {
                // (The target address mode is clamp to edge; the reference is in bounds.)
                let (tx, ty) = ((tc.0 + x).clamp(0, W - 1), (tc.1 + y).clamp(0, H - 1));
                let target = t[(ty * W + tx) as usize] as f32 / 255.0;
                let reference = r[((rc.1 + y) * W + rc.0 + x) as usize] as f32 / 255.0;
                let d = (reference - target).abs();
                sum += if ssd { d * d } else { d };
            }
        }
        sum
    }

    fn window(t: &[u8], r: &[u8], tc: (i32, i32), rc: (i32, i32), bs: (i32, i32), win: (i32, i32), max: bool, ssd: bool) -> [f32; 4] {
        let mut best = if max { f32::NEG_INFINITY } else { f32::INFINITY };
        let mut at = (0, 0);
        for x in 0..win.0 {
            for y in 0..win.1 {
                let m = model(t, r, (tc.0 + x, tc.1 + y), rc, bs, ssd);
                if (!max && m < best) || (max && m > best) {
                    best = m;
                    at = (x, y);
                }
            }
        }
        [best, at.0 as f32, at.1 as f32, 0.0]
    }

    fn upload(a: &DawnAdapter, data: &[u8]) -> TextureViewId {
        let tex = a.create_texture(&TextureDesc {
            label: "r8",
            size: Extent3d::d2(W as u32, H as u32),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R8Unorm,
            usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST,
            view_formats: vec![],
        });
        // (Rows of a buffer to texture copy are padded to 256 bytes.)
        let mut rows = vec![0u8; 256 * H as usize];
        for y in 0..H as usize {
            rows[y * 256..y * 256 + W as usize].copy_from_slice(&data[y * W as usize..(y + 1) * W as usize]);
        }
        let src = a.create_buffer(&BufferDesc { label: "rows", size: rows.len() as u64, usage: buffer_usage::COPY_SRC | buffer_usage::COPY_DST });
        a.write_buffer(src, 0, &rows);
        a.submit(CommandList {
            writes: vec![],
            commands: vec![Command::CopyBufferToTexture {
                src: BufferCopy { buffer: src, offset: 0, bytes_per_row: 256, rows_per_image: H as u32 },
                dst: TextureCopy { texture: tex, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
                size: Extent3d::d2(W as u32, H as u32),
            }],
        });
        a.create_texture_view(tex, &TextureViewDesc::default())
    }

    #[test]
    fn window_and_gather_block_matches_follow_the_specification() {
        let a = match DawnAdapter::new(&options()) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("skipped: no Dawn adapter: {e}");
                return;
            }
        };
        let words = common::words("qcom_exec.comp");
        let info = analyze(&words, "main", Stage::Compute).unwrap();
        assert!(info.resources.iter().any(|r| matches!(r.kind, ResourceKind::SampledImage(_))));
        let map = common::binding_map(&info);
        let wgsl = generate(&words, "main", Stage::Compute, &HashMap::new(), &map).unwrap().wgsl;
        // (Two sampled images: the target's record is the first.)
        assert_eq!(map.state_records, 2);

        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 24) as u8
        };
        let target: Vec<u8> = (0..W * H).map(|_| random()).collect();
        let reference: Vec<u8> = (0..W * H).map(|_| random()).collect();
        let (target_view, reference_view) = (upload(&a, &target), upload(&a, &reference));
        let sampler = a.create_sampler(&SamplerDesc::default());

        let state_size = (STATE_BYTES + 2 * SAMPLER_STATE_BYTES) as u64;
        let state = a.create_buffer(&BufferDesc { label: "state", size: state_size, usage: buffer_usage::STORAGE | buffer_usage::COPY_DST });
        let out = a.create_buffer(&BufferDesc { label: "out", size: 6 * 16, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC });
        let texture = |binding| BindGroupLayoutEntry {
            binding,
            visibility: shader_stage::COMPUTE,
            ty: BindingType::Texture { sample_type: SampleType::Float, view_dimension: ViewDimension::D2, multisampled: false },
        };
        let buffer = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty: BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: 0 } };
        let layout = a.create_bind_group_layout(&BindGroupLayoutDesc {
            entries: vec![
                texture(0),
                texture(1),
                BindGroupLayoutEntry { binding: 2, visibility: shader_stage::COMPUTE, ty: BindingType::Sampler(SamplerBindingType::Filtering) },
                buffer(3, BufferBindingType::Storage),
                buffer(VK_STATE_BINDING, BufferBindingType::ReadOnlyStorage),
            ],
        });
        let pl = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![layout] });
        let module = a.create_shader_module(&ShaderModuleDesc { label: "qcom_exec".into(), wgsl: wgsl.clone() });
        let pipe = a.create_compute_pipeline(&ComputePipelineDesc { label: "qcom_exec".into(), layout: pl, compute: ProgrammableStage { module, entry_point: "vk_main".into() } });
        let bg = a.create_bind_group(&BindGroupDesc {
            layout,
            entries: vec![
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(target_view) },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(reference_view) },
                BindGroupEntry { binding: 2, resource: BindingResource::Sampler(sampler) },
                BindGroupEntry { binding: 3, resource: BindingResource::Buffer { buffer: out, offset: 0, size: None } },
                BindGroupEntry { binding: VK_STATE_BINDING, resource: BindingResource::Buffer { buffer: state, offset: 0, size: None } },
            ],
        });

        // Blocks and windows that run off the right and bottom edges of the target (clamp to edge).
        for (tc, rc, bs, win) in [((3, 2), (5, 4), (3, 2), (4, 3)), ((12, 9), (6, 7), (4, 4), (5, 4)), ((0, 0), (0, 0), (1, 1), (8, 1))] {
            for max in [false, true] {
                let mut bytes = vec![0u8; state_size as usize];
                for (i, v) in [tc.0, tc.1, rc.0, rc.1, bs.0, bs.1].into_iter().enumerate() {
                    bytes[i * 4..i * 4 + 4].copy_from_slice(&(v as u32).to_le_bytes());
                }
                // The target's record: no border, nothing swizzled, clamp to edge on both axes, the window in the word at byte 40.
                let record = STATE_BYTES as usize;
                bytes[record + 28..record + 32].copy_from_slice(&0b0101i32.to_le_bytes());
                bytes[record + 36..record + 40].copy_from_slice(&32.0f32.to_le_bytes());
                bytes[record + 40..record + 44].copy_from_slice(&window_word(win.0 as u32, win.1 as u32, max).to_le_bytes());
                a.write_buffer(state, 0, &bytes);
                a.submit(CommandList {
                    writes: vec![],
                    commands: vec![
                        Command::BeginComputePass,
                        Command::SetComputePipeline(pipe),
                        Command::SetBindGroup { index: 0, group: bg, dynamic_offsets: vec![] },
                        Command::Dispatch { x: 1, y: 1, z: 1 },
                        Command::EndComputePass,
                    ],
                });
                let rb = a.readback(&ReadSource::Buffer { buffer: out, offset: 0, size: 6 * 16 });
                assert_eq!(a.wait(rb.future, u64::MAX), WaitResult::Completed);
                let got: Vec<f32> = a.take_readback(rb.id).expect("readback").chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let errors = a.take_errors();
                assert!(errors.is_empty(), "{errors:?}\n{wgsl}");
                let close = |got: &[f32], want: [f32; 4], what: &str| {
                    for k in 0..4 {
                        assert!((got[k] - want[k]).abs() < 1e-4, "{what} {tc:?} {rc:?} {bs:?} {win:?} max {max}: {got:?} against {want:?}");
                    }
                };
                // The window form: the least or the greatest metric of the window, and where it is.
                close(&got[0..4], window(&target, &reference, tc, rc, bs, win, max, false), "window sad");
                close(&got[4..8], window(&target, &reference, tc, rc, bs, win, max, true), "window ssd");
                // The gather form: the metrics at four positions in a row.
                let gather = |ssd| std::array::from_fn(|k| model(&target, &reference, (tc.0 + k as i32, tc.1), rc, bs, ssd));
                close(&got[8..12], gather(false), "gather sad");
                close(&got[12..16], gather(true), "gather ssd");
                // The plain forms (the first component).
                close(&got[16..20], [model(&target, &reference, tc, rc, bs, false), 0.0, 0.0, 0.0], "sad");
                close(&got[20..24], [model(&target, &reference, tc, rc, bs, true), 0.0, 0.0, 0.0], "ssd");
            }
        }
    }
}

#[test]
fn the_robust_raw_access_chains_validate_in_tint() {
    let dawn = match DawnAdapter::new(&options()) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipped: no Dawn adapter: {e}");
            return;
        }
    };
    let stage = vk_shader::Stage::Compute;
    let mut failures = Vec::new();
    // The buffers as bindings of their own, and in the arena of the device addresses.
    for (name, arena) in [("raw_access_chain.comp", false), ("raw_access_chain.comp", true), ("raw_access_chain_wide.comp", false), ("raw_access_chain_wide.comp", true)] {
        let w = common::words(name);
        let info = vk_shader::analyze(&w, "main", stage).unwrap();
        let mut map = common::binding_map(&info);
        map.robust = vk_shader::Robust { buffers: true, arena_buffers: arena, ..Default::default() };
        if arena {
            map.bda = Some((0, vk_shader::VK_ARENA_BINDING));
            map.bda_writable = true;
        }
        for e in map.entries.iter_mut().filter(|e| e.state.is_none()) {
            e.state = Some(map.state_records);
            map.state_records += 1;
        }
        let wgsl = vk_shader::generate(&w, "main", stage, &std::collections::HashMap::new(), &map).unwrap().wgsl;
        let errors = validate(&dawn, &format!("{name} (robust)"), &wgsl);
        if !errors.is_empty() {
            failures.push(format!("{name}, arena {arena}:\n{}\n--- wgsl\n{wgsl}", errors.join("\n")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

#[test]
fn the_sparse_checked_blocks_validate_in_tint() {
    let dawn = match DawnAdapter::new(&options()) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipped: no Dawn adapter: {e}");
            return;
        }
    };
    let stage = vk_shader::Stage::Compute;
    let mut failures = Vec::new();
    for name in ["storage.comp", "raw_access_chain.comp", "raw_access_chain_wide.comp"] {
        let w = common::words(name);
        let info = vk_shader::analyze(&w, "main", stage).unwrap();
        let mut map = common::binding_map(&info);
        map.robust = vk_shader::Robust { buffers: true, sparse_buffers: true, ..Default::default() };
        for e in map.entries.iter_mut().filter(|e| e.state.is_none()) {
            e.state = Some(map.state_records);
            map.state_records += 1;
        }
        // (Every binding of a storage buffer gets the record of its ranges; the read-only ones ignore it.)
        let mut next = 200;
        for e in map.entries.iter_mut().filter(|e| e.group == 0 && e.sampler.is_none() && e.faces.is_none()) {
            e.residency = Some(next);
            next += 1;
        }
        let wgsl = match vk_shader::generate(&w, "main", stage, &std::collections::HashMap::new(), &map) {
            Ok(m) => m.wgsl,
            Err(e) => {
                failures.push(format!("{name}: {e}"));
                continue;
            }
        };
        let errors = validate(&dawn, &format!("{name} (sparse checked)"), &wgsl);
        if !errors.is_empty() {
            failures.push(format!("{name}:\n{}\n--- wgsl\n{wgsl}", errors.join("\n")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// A pipeline that pools its tensors (`Robust::pooled_tensors`) on the device: sixteen tensors of one stage, twelve read and four written,
/// share one storage buffer, each from the word its state record gives.
mod tensor_pool_exec {
    use super::*;
    use gpu::*;
    use std::collections::HashMap;
    use vk_shader::{analyze, generate, Stage, SAMPLER_STATE_BYTES, STATE_BYTES, VK_STATE_BINDING};

    const TENSORS: u32 = 16;
    const WRITTEN: u32 = 4;
    const ELEMENTS: u32 = 16;
    /// Bytes between the starts of the parts of the tensors in the pool (a gap of eight bytes follows each part).
    const PART: u64 = ELEMENTS as u64 * 4 + 8;
    const SENTINEL: u32 = 0xdead_beef;

    #[test]
    fn sixteen_tensors_in_one_stage_share_a_buffer_and_are_read_and_written_at_their_bases() {
        let a = match DawnAdapter::new(&options()) {
            Ok(a) => a,
            Err(e) => {
                eprintln!("skipped: no Dawn adapter: {e}");
                return;
            }
        };
        let words = common::tensors_module(TENSORS, WRITTEN);
        let info = analyze(&words, "main", Stage::Compute).unwrap();
        let map = common::pooled_tensor_binding_map(&info);
        let wgsl = generate(&words, "main", Stage::Compute, &HashMap::new(), &map).unwrap().wgsl;
        assert_eq!(map.state_records, 2 * TENSORS);

        // The pool: the elements of a read tensor are known, the ones of a written tensor and the gaps are a sentinel.
        let read = (TENSORS - WRITTEN) as usize;
        let mut pool = vec![SENTINEL; (PART * TENSORS as u64 / 4) as usize];
        let value = |t: usize, g: usize| (t as u32 + 1) * 1000 + g as u32;
        for t in 0..read {
            for g in 0..ELEMENTS as usize {
                pool[t * PART as usize / 4 + g] = value(t, g);
            }
        }
        // The state: the shape of each tensor (one dimension of sixteen elements, the stride of a word), then the word its part starts at.
        let records = 2 * TENSORS as usize;
        let state_size = STATE_BYTES as usize + records * SAMPLER_STATE_BYTES as usize;
        let mut state = vec![0u8; state_size];
        for t in 0..TENSORS as usize {
            let shape = STATE_BYTES as usize + 2 * t * SAMPLER_STATE_BYTES as usize;
            state[shape..shape + 4].copy_from_slice(&ELEMENTS.to_le_bytes());
            state[shape + 24..shape + 28].copy_from_slice(&4u32.to_le_bytes());
            let base = shape + SAMPLER_STATE_BYTES as usize;
            state[base..base + 4].copy_from_slice(&((t as u64 * PART / 4) as u32).to_le_bytes());
        }

        let pool_bytes: Vec<u8> = pool.iter().flat_map(|w| w.to_le_bytes()).collect();
        let usage = buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST;
        let pool_buffer = a.create_buffer(&BufferDesc { label: "tensor pool", size: pool_bytes.len() as u64, usage });
        a.write_buffer(pool_buffer, 0, &pool_bytes);
        let state_buffer = a.create_buffer(&BufferDesc { label: "state", size: state_size as u64, usage });
        a.write_buffer(state_buffer, 0, &state);
        let data = a.create_buffer(&BufferDesc { label: "data", size: ELEMENTS as u64 * 4, usage });
        let entry = |binding, ty| BindGroupLayoutEntry { binding, visibility: shader_stage::COMPUTE, ty: BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: 0 } };
        let layout = a.create_bind_group_layout(&BindGroupLayoutDesc {
            entries: vec![entry(0, BufferBindingType::Storage), entry(TENSORS, BufferBindingType::Storage), entry(VK_STATE_BINDING, BufferBindingType::ReadOnlyStorage)],
        });
        let pl = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![layout] });
        let module = a.create_shader_module(&ShaderModuleDesc { label: "tensor pool".into(), wgsl: wgsl.clone() });
        let pipe = a.create_compute_pipeline(&ComputePipelineDesc { label: "tensor pool".into(), layout: pl, compute: ProgrammableStage { module, entry_point: "vk_main".into() } });
        let buffer = |binding, buffer| BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset: 0, size: None } };
        let bg = a.create_bind_group(&BindGroupDesc { layout, entries: vec![buffer(0, pool_buffer), buffer(TENSORS, data), buffer(VK_STATE_BINDING, state_buffer)] });
        a.submit(CommandList {
            writes: vec![],
            commands: vec![
                Command::BeginComputePass,
                Command::SetComputePipeline(pipe),
                Command::SetBindGroup { index: 0, group: bg, dynamic_offsets: vec![] },
                Command::Dispatch { x: 1, y: 1, z: 1 },
                Command::EndComputePass,
            ],
        });
        let words_of = |buffer, size: u64| -> Vec<u32> {
            let rb = a.readback(&ReadSource::Buffer { buffer, offset: 0, size });
            assert_eq!(a.wait(rb.future, u64::MAX), WaitResult::Completed);
            a.take_readback(rb.id).expect("readback").chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let (got_pool, got_data) = (words_of(pool_buffer, pool_bytes.len() as u64), words_of(data, ELEMENTS as u64 * 4));
        let errors = a.take_errors();
        assert!(errors.is_empty(), "{errors:?}\n{wgsl}");

        // The sum of the elements of the read tensors, weighted by their numbers plus one.
        let sum = |g: usize| (0..read).map(|t| (t as u32 + 1) * value(t, g)).fold(0u32, u32::wrapping_add);
        assert_eq!(got_data, (0..ELEMENTS as usize).map(sum).collect::<Vec<_>>(), "the buffer next to the pool");
        for t in 0..TENSORS as usize {
            for g in 0..ELEMENTS as usize {
                let want = if t < read { value(t, g) } else { sum(g).wrapping_add((t - read) as u32) };
                assert_eq!(got_pool[t * PART as usize / 4 + g], want, "tensor {t}, element {g}");
            }
            // (The gap after the part is untouched.)
            let gap = t * PART as usize / 4 + ELEMENTS as usize;
            assert_eq!(&got_pool[gap..gap + 2], &[SENTINEL, SENTINEL], "the gap after tensor {t}");
        }
    }
}
