//! The step `r` of WebGPU's depth bias (`depthBias`, in units of the format's `r`) on a fixed-point GL depth format, measured
//! once per context and format, so that a draw with nonzero units need not write `frag_depth` (which turns off early depth
//! tests: shadow maps).
//!
//! GL 4.6 14.6.5 leaves `r` (the minimum resolvable difference) to the implementation: for a fixed-point depth buffer it is
//! constant over the whole range, and two polygons whose depths differ by `r` must get distinct depth values. WebGPU leaves the
//! `r` of a unorm format to the backend too (Vulkan: a constant of the format, up to `2 * 2^-n` without VK_EXT_depth_bias_control;
//! D3D: the format's smallest step), and `depth24plus` is stored as D24 unorm or as D32 float depending on the backend and the
//! device (float storage takes the float rule `2^(e - 23)`, which varies with the depth: no constant `r`). None of it can be
//! asked, so it is measured: flat triangles at depths `z` across [0, 1] (each one off the format's rounding midpoints) are drawn
//! with depth bias 0 (the reference) and with biases `PROBE_BIASES` (some with a bias clamp), each into a pixel of its own of a
//! depth texture of the format; a second pass samples that texture into an `r32float` target, which is read back. The
//! hardware's bias is native-GL-conformant when every biased depth is the reference's moved by exactly `b * m` steps of the
//! format (`m` a small whole number, the same at every depth: a constant `r = m * 2^-n`, and `b = 1` moves the depth: resolvable),
//! the clamped cases by the clamp. Twilight then takes `r := m * 2^-n` as GL's `r` of that format everywhere: the pipeline's
//! bias is GL's units themselves, and the paths that apply the offset in the fragment stage (polygons drawn as lines / points,
//! the GL_DEPTH_CLAMP emulation, narrowed depth ranges, per-sample stand-ins, the depth-only module) add `fround(r * units)`
//! to the rasterized depth before the format rounds it, as the hardware does. Anything else (float storage, a step that is not
//! constant, no blocking wait, a device lost, the null adapter) keeps the emulation with the format's default `r`.

use gpu::{
    shader_stage, texture_usage, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindingResource, BindingType,
    ColorAttachment, ColorTargetState, Command, CommandList, CompareFunction, CullMode, DepthStencilAttachment, DepthStencilState, Extent3d,
    GraphicsAdapter, LoadOp, MultisampleState, Origin3d, PipelineLayoutDesc, PrimitiveState, PrimitiveTopology, ProgrammableStage, ReadSource,
    RenderPassDesc, RenderPipelineDesc, Resource, SampleType, ShaderModuleDesc, StencilFaceState, TextureAspect, TextureDesc, TextureDimension,
    TextureFormat, TextureViewDesc, ViewDimension, WaitResult,
};

/// The fixed-point depth formats whose bias is probed, in the order of [`format_slot`].
pub(crate) const PROBED_FORMATS: [TextureFormat; 3] = [TextureFormat::Depth16Unorm, TextureFormat::Depth24Plus, TextureFormat::Depth24PlusStencil8];

/// The state of the probe of a format (`Context::depth_bias_probed`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum BiasStep {
    /// Not probed yet.
    Unprobed,
    /// The pipeline's bias is not a constant, resolvable step: the fragment-stage emulation with the default `r`.
    Emulated,
    /// The pipeline's bias moves depths by this constant `r` per unit: GL's `r` of the format, applied natively.
    Native(f64),
}

/// The slot of `fmt` in [`PROBED_FORMATS`] (`None`: not probed: float formats keep WebGPU's float rule, which is GL's).
pub(crate) fn format_slot(fmt: TextureFormat) -> Option<usize> {
    PROBED_FORMATS.iter().position(|&f| f == fmt)
}

/// The bits `n` of the unorm representation of a probed format.
pub(crate) fn hw_bits(fmt: TextureFormat) -> Option<u32> {
    match fmt {
        TextureFormat::Depth16Unorm => Some(16),
        TextureFormat::Depth24Plus | TextureFormat::Depth24PlusStencil8 => Some(24),
        _ => None,
    }
}

/// The pipeline depth bias that applies GL's constant `r_gl * units` on a format whose measured hardware step is `r_hw`:
/// `units * r_gl / r_hw` when that ratio is a power of two (with `r_gl = r_hw`, the units themselves) and the bias is an
/// integer the device converts to f32 exactly (|b| <= 2^24). `None`: the bias cannot represent it (fractional units).
pub(crate) fn native_bias_units(units: f64, r_gl: f64, r_hw: f64) -> Option<i32> {
    let ratio = r_gl / r_hw;
    if !(ratio.is_finite() && ratio >= 1.0 && ratio.fract() == 0.0 && (ratio as u64).is_power_of_two()) {
        return None;
    }
    let b = units * ratio;
    (b.is_finite() && b.fract() == 0.0 && b.abs() <= f64::from(1u32 << 24)).then_some(b as i32)
}

/// The biases of the probe (after the reference, bias 0, of every depth): `(bias, clamp)` with the clamp in steps of `2^-n` (0:
/// none).
pub(crate) const PROBE_BIASES: [(i32, i32); 9] = [(1, 0), (2, 0), (3, 0), (7, 0), (100, 0), (-1, 0), (-5, 0), (100, 40), (-100, -40)];

/// The depths of the probe, as fractions of [0, 1] (each moved off the format's rounding midpoints by [`probe_depths`]). Not
/// near 0.5: there depth24's f32 depths fall on D24's midpoints. 0.0005 is far enough from 0 for bias -5 at up to 4 steps per
/// unit on depth16 (and in a low binade, where float storage's bias step is tiny).
const PROBE_ANCHORS: [f64; 8] = [0.0005, 0.02, 0.1, 0.3, 0.45, 0.62, 0.8, 0.97];

/// The largest hardware step accepted, in steps of the format (Vulkan allows two).
const MAX_STEPS: i64 = 4;

/// The pixels per depth: the reference and [`PROBE_BIASES`].
const PER_DEPTH: usize = 1 + PROBE_BIASES.len();

/// The probe's depths of a format of `bits` bits: f32 depths near [`PROBE_ANCHORS`] whose position on the format's grid
/// (`z * (2^n - 1)`) is at most 0.4 of a step from a whole step, so that a bias of whole steps rounds the same way.
pub(crate) fn probe_depths(bits: u32) -> Vec<f32> {
    let q = ((1u64 << bits) - 1) as f64;
    PROBE_ANCHORS
        .iter()
        .map(|&a| {
            let mut z = a as f32;
            for _ in 0..256 {
                let x = f64::from(z) * q;
                if (x - x.round()).abs() <= 0.4 {
                    break;
                }
                z = f32::from_bits(z.to_bits() + 1);
            }
            z
        })
        .collect()
}

/// The step of the format (`k` of `k / (2^n - 1)`) a depth read back as `d` holds: the nearest one, by the f32 value the
/// sampling returns for it.
fn decode(d: f32, q: f64) -> i64 {
    let x = (f64::from(d) * q).round() as i64;
    (x - 1..=x + 1).min_by(|a, b| {
        let da = (f64::from((*a as f64 / q) as f32) - f64::from(d)).abs();
        let db = (f64::from((*b as f64 / q) as f32) - f64::from(d)).abs();
        da.total_cmp(&db)
    })
    .unwrap_or(x)
}

/// The hardware's bias step of a format of `bits` bits from the depths read back (`read[j * PER_DEPTH + s]`: depth `j`, `s` 0
/// the reference, else bias `PROBE_BIASES[s - 1]`): `Ok(r)` with `r = m * 2^-n` when every bias moved every depth by exactly
/// `b * m` steps (clamped cases: by the clamp), `m` in 1..=[`MAX_STEPS`]; `Err`: why not.
pub(crate) fn analyze(bits: u32, depths: &[f32], read: &[f32]) -> Result<f64, String> {
    let q = ((1u64 << bits) - 1) as f64;
    if depths.is_empty() || read.len() < depths.len() * PER_DEPTH {
        return Err(format!("{} of {} depths read", read.len(), depths.len() * PER_DEPTH));
    }
    if let Some(d) = read.iter().find(|d| !(d.is_finite() && (0.0..=1.0).contains(*d))) {
        return Err(format!("depth {d} read"));
    }
    let step = |j: usize, s: usize| decode(read[j * PER_DEPTH + s], q) - decode(read[j * PER_DEPTH], q);
    // m from bias 100 at the middle depth.
    let s100 = 1 + PROBE_BIASES.iter().position(|&b| b == (100, 0)).unwrap_or(0);
    let mid = depths.len() / 2;
    let d100 = step(mid, s100);
    if d100 % 100 != 0 || !(1..=MAX_STEPS).contains(&(d100 / 100)) {
        return Err(format!("bias 100 moved z {} by {d100} steps (not a whole step 1..={MAX_STEPS} per unit)", depths[mid]));
    }
    let m = d100 / 100;
    for (j, z) in depths.iter().enumerate() {
        for (i, &(b, c)) in PROBE_BIASES.iter().enumerate() {
            let full = i64::from(b) * m;
            let biased = match c {
                0 => full,
                c if c > 0 => full.min(i64::from(c)),
                c => full.max(i64::from(c)),
            };
            // (The biased depth is limited to [0, 1] after the offset, GL 14.6.5: no more steps than lie between the depth and an end.)
            let k0 = decode(read[j * PER_DEPTH], q);
            let want = (k0 + biased).clamp(0, q as i64) - k0;
            let got = step(j, 1 + i);
            if got != want {
                return Err(format!("z {z}: bias {b} clamp {c} moved {got} steps, {want} expected for {m} steps per unit (not constant: float storage?)"));
            }
        }
    }
    Ok(m as f64 * 2f64.powi(-(bits as i32)))
}

/// The WGSL of the probe of `depths`: `vs` (depth `Z[instance]`; the biased depth pass has no fragment stage) and `fs_read`
/// (the depth texture's texel at the fragment, into `r32float`).
pub(crate) fn probe_wgsl(depths: &[f32]) -> String {
    format!(
        "var<private> Z: array<u32, {n}> = array<u32, {n}>({list});\n\
         @group(0) @binding(0) var dt: texture_depth_2d;\n\
         @vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
         \x20 let x = select(-1.0f, 3.0f, v == 1u);\n\
         \x20 let y = select(-1.0f, 3.0f, v == 2u);\n\
         \x20 return vec4<f32>(x, y, bitcast<f32>(Z[i]), 1.0f);\n\
         }}\n\
         @fragment fn fs_read(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {{\n\
         \x20 return vec4<f32>(textureLoad(dt, vec2<i32>(i32(p.x), i32(p.y)), 0), 0.0f, 0.0f, 1.0f);\n\
         }}",
        n = depths.len(),
        list = depths.iter().map(|x| format!("{}u", x.to_bits())).collect::<Vec<_>>().join(", ")
    )
}

/// Runs the probe of `fmt` on `adapter` (blocking; once per context and format, see `Context::depth_bias_step`): `Some(r)`
/// the measured constant step per unit of the pipeline's bias, `None` the emulation.
pub(crate) fn probe(adapter: &dyn GraphicsAdapter, fmt: TextureFormat) -> Option<f64> {
    let log = std::env::var_os("TWILIGHT_PROBE_LOG").is_some();
    let bits = hw_bits(fmt)?;
    // (The null adapter of the unit tests runs nothing, and its record of submissions stays the draws'.)
    if adapter.info().backend == "null" || gpu::try_sync_active() {
        if log {
            eprintln!("Twilight: depth bias probe {fmt:?} skipped (backend {}, sync active {}): emulation", adapter.info().backend, gpu::try_sync_active());
        }
        return None;
    }
    let depths = probe_depths(bits);
    let n = (depths.len() * PER_DEPTH) as u32;
    let mut made: Vec<Resource> = Vec::new();
    let depth = adapter.create_texture(&TextureDesc {
        label: "Twilight depth bias probe",
        size: Extent3d::d2(n, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: fmt,
        usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING,
        view_formats: Vec::new(),
    });
    made.push(Resource::Texture(depth));
    let color = adapter.create_texture(&TextureDesc {
        label: "Twilight depth bias probe depths",
        size: Extent3d::d2(n, 1),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::R32Float,
        usage: texture_usage::RENDER_ATTACHMENT | texture_usage::COPY_SRC,
        view_formats: Vec::new(),
    });
    made.push(Resource::Texture(color));
    let depth_view = adapter.create_texture_view(depth, &TextureViewDesc::default());
    made.push(Resource::TextureView(depth_view));
    let depth_sampled = adapter.create_texture_view(depth, &TextureViewDesc { aspect: TextureAspect::DepthOnly, ..TextureViewDesc::default() });
    made.push(Resource::TextureView(depth_sampled));
    let color_view = adapter.create_texture_view(color, &TextureViewDesc::default());
    made.push(Resource::TextureView(color_view));
    let module = adapter.create_shader_module(&ShaderModuleDesc { label: "Twilight depth bias probe".into(), wgsl: probe_wgsl(&depths) });
    made.push(Resource::ShaderModule(module));
    let bgl = adapter.create_bind_group_layout(&BindGroupLayoutDesc {
        entries: vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: shader_stage::FRAGMENT,
            ty: BindingType::Texture { sample_type: SampleType::Depth, view_dimension: ViewDimension::D2, multisampled: false },
        }],
    });
    made.push(Resource::BindGroupLayout(bgl));
    let empty_layout = adapter.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: Vec::new() });
    made.push(Resource::PipelineLayout(empty_layout));
    let read_layout = adapter.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![bgl] });
    made.push(Resource::PipelineLayout(read_layout));
    let group = adapter.create_bind_group(&BindGroupDesc { layout: bgl, entries: vec![BindGroupEntry { binding: 0, resource: BindingResource::TextureView(depth_sampled) }] });
    made.push(Resource::BindGroup(group));
    let primitive = PrimitiveState { topology: PrimitiveTopology::TriangleList, strip_index_format: None, front_ccw: true, cull_mode: CullMode::None, unclipped_depth: false };
    let step = 2f64.powi(-(bits as i32));
    // The biased pipelines (depth only, depth test ALWAYS): the reference (bias 0), then PROBE_BIASES.
    let biased: Vec<gpu::RenderPipelineId> = std::iter::once((0, 0))
        .chain(PROBE_BIASES.iter().copied())
        .map(|(bias, clamp)| {
            let p = adapter.create_render_pipeline(&RenderPipelineDesc {
                label: "Twilight depth bias probe".into(),
                layout: empty_layout,
                vertex: ProgrammableStage { module, entry_point: "vs".into() },
                vertex_buffers: Vec::new(),
                fragment: None,
                targets: Vec::new(),
                primitive,
                depth_stencil: Some(DepthStencilState {
                    format: fmt,
                    depth_write_enabled: true,
                    depth_compare: CompareFunction::Always,
                    stencil_front: StencilFaceState::default(),
                    stencil_back: StencilFaceState::default(),
                    stencil_read_mask: 0xFFFF_FFFF,
                    stencil_write_mask: 0,
                    depth_bias: bias,
                    depth_bias_slope_scale: 0.0,
                    depth_bias_clamp: (f64::from(clamp) * step) as f32,
                }),
                multisample: MultisampleState::default(),
            });
            made.push(Resource::RenderPipeline(p));
            p
        })
        .collect();
    let read = adapter.create_render_pipeline(&RenderPipelineDesc {
        label: "Twilight depth bias probe read".into(),
        layout: read_layout,
        vertex: ProgrammableStage { module, entry_point: "vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module, entry_point: "fs_read".into() }),
        targets: vec![Some(ColorTargetState { format: TextureFormat::R32Float, blend: None, write_mask: 0xF })],
        primitive,
        depth_stencil: None,
        multisample: MultisampleState::default(),
    });
    made.push(Resource::RenderPipeline(read));
    let mut cmds = vec![Command::BeginRenderPass(RenderPassDesc {
        color: Vec::new(),
        depth_stencil: Some(DepthStencilAttachment::new(depth_view, fmt, Some(LoadOp::Clear(1.0)), Some(LoadOp::Clear(0)))),
        occlusion_query_set: None,
    })];
    for (j, _) in depths.iter().enumerate() {
        for (s, &p) in biased.iter().enumerate() {
            let x = (j * PER_DEPTH + s) as u32;
            cmds.push(Command::SetViewport { x: x as f32, y: 0.0, width: 1.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 });
            cmds.push(Command::SetScissorRect { x, y: 0, width: 1, height: 1 });
            cmds.push(Command::SetRenderPipeline(p));
            cmds.push(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: j as u32 });
        }
    }
    cmds.push(Command::EndRenderPass);
    cmds.push(Command::BeginRenderPass(RenderPassDesc {
        color: vec![Some(ColorAttachment { view: color_view, resolve_target: None, depth_slice: None, load: LoadOp::Clear([0.0; 4]), store: true })],
        depth_stencil: None,
        occlusion_query_set: None,
    }));
    cmds.push(Command::SetRenderPipeline(read));
    cmds.push(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    cmds.push(Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 });
    cmds.push(Command::EndRenderPass);
    adapter.submit(CommandList { writes: Vec::new(), commands: cmds });
    let rb = adapter.readback(&ReadSource::Texture {
        texture: color,
        mip_level: 0,
        origin: Origin3d::default(),
        size: Extent3d::d2(n, 1),
        aspect: TextureAspect::All,
        bytes_per_texel: 4,
    });
    let res = match adapter.wait(rb.future, 10_000_000_000) {
        WaitResult::Completed => match adapter.take_readback(rb.id) {
            Some(d) if d.len() >= n as usize * 4 => {
                let vals: Vec<f32> = d.chunks_exact(4).take(n as usize).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                if log {
                    // The steps every bias moved each depth by (after the depth's reference step).
                    let q = ((1u64 << bits) - 1) as f64;
                    let rows: Vec<String> = depths
                        .iter()
                        .enumerate()
                        .map(|(j, z)| {
                            let k0 = decode(vals[j * PER_DEPTH], q);
                            let ds: Vec<String> = (1..PER_DEPTH).map(|s| (decode(vals[j * PER_DEPTH + s], q) - k0).to_string()).collect();
                            format!("z {z} (step {k0}): {}", ds.join(" "))
                        })
                        .collect();
                    eprintln!("Twilight: depth bias probe {fmt:?}: biases {PROBE_BIASES:?} moved\n  {}", rows.join("\n  "));
                }
                analyze(bits, &depths, &vals)
            }
            _ => Err("no data".into()),
        },
        _ => {
            adapter.release_readback(rb.id);
            Err("no blocking wait / not completed".into())
        }
    };
    for r in made.into_iter().rev() {
        adapter.release(r);
    }
    if log {
        match &res {
            Ok(r) => eprintln!("Twilight: depth bias probe {fmt:?}: constant step r = {r:e} ({} x 2^-{bits}): native depth bias, GL r = {r:e}", r / 2f64.powi(-(bits as i32))),
            Err(e) => eprintln!("Twilight: depth bias probe {fmt:?}: {e}: emulation (GL r of the format's default)"),
        }
    }
    res.ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_bias_needs_a_power_of_two_ratio_and_integer_units() {
        // GL r = the measured step: the units themselves.
        assert_eq!(native_bias_units(3.0, 2f64.powi(-16), 2f64.powi(-16)), Some(3));
        assert_eq!(native_bias_units(-7.0, 2f64.powi(-15), 2f64.powi(-15)), Some(-7));
        assert_eq!(native_bias_units(0.5, 2f64.powi(-16), 2f64.powi(-16)), None);
        // A GL r twice the step: twice the units (half units too).
        assert_eq!(native_bias_units(3.0, 2f64.powi(-23), 2f64.powi(-24)), Some(6));
        assert_eq!(native_bias_units(0.5, 2f64.powi(-23), 2f64.powi(-24)), Some(1));
        assert_eq!(native_bias_units(0.25, 2f64.powi(-23), 2f64.powi(-24)), None);
        // OpenGL ES depth16unorm (r = 1.5 / 65535): never.
        assert_eq!(native_bias_units(2.0, 1.5 / 65535.0, 2f64.powi(-16)), None);
        // Beyond what f32 holds exactly.
        assert_eq!(native_bias_units(f64::from(1u32 << 24) + 1.0, 2f64.powi(-16), 2f64.powi(-16)), None);
        assert_eq!(native_bias_units(f64::from(1u32 << 24), 2f64.powi(-16), 2f64.powi(-16)), Some(1 << 24));
    }

    /// What a device reads back for `depths` when its bias moves a depth `z` by `offset(z, b)` before the rounding of a format
    /// of `bits` bits (unorm storage), clamped per `PROBE_BIASES`.
    fn simulate(bits: u32, depths: &[f32], offset: impl Fn(f64, f64) -> f64, unorm: bool) -> Vec<f32> {
        let q = ((1u64 << bits) - 1) as f64;
        let mut out = Vec::new();
        for &z in depths {
            let z = f64::from(z);
            for (b, c) in std::iter::once((0, 0)).chain(PROBE_BIASES.iter().copied()) {
                let mut o = offset(z, f64::from(b));
                let c = f64::from(c) * 2f64.powi(-(bits as i32));
                if c > 0.0 {
                    o = o.min(c);
                } else if c < 0.0 {
                    o = o.max(c);
                }
                let d = (z + o).clamp(0.0, 1.0);
                out.push(if unorm { ((d * q).round() / q) as f32 } else { d as f32 });
            }
        }
        out
    }

    #[test]
    fn analyze_measures_a_constant_resolvable_step() {
        for bits in [16, 24] {
            let ds = probe_depths(bits);
            assert_eq!(ds.len(), PROBE_ANCHORS.len());
            let q = ((1u64 << bits) - 1) as f64;
            assert!(ds.iter().all(|&z| (0.0..1.0).contains(&z) && {
                let x = f64::from(z) * q;
                (x - x.round()).abs() <= 0.4
            }));
            let n = 2f64.powi(-(bits as i32));
            // One or two steps per unit (2^-n or 1 / (2^n - 1)): r = m * 2^-n.
            for m in [1.0, 2.0] {
                assert_eq!(analyze(bits, &ds, &simulate(bits, &ds, |_, b| b * m * n, true)), Ok(m * n));
                assert_eq!(analyze(bits, &ds, &simulate(bits, &ds, |_, b| b * m / q, true)), Ok(m * n));
            }
            // Not a whole step per unit, too small to resolve, or zeros (nothing ran).
            assert!(analyze(bits, &ds, &simulate(bits, &ds, |_, b| b * 1.5 * n, true)).is_err());
            assert!(analyze(bits, &ds, &simulate(bits, &ds, |_, b| b * 0.25 * n, true)).is_err());
            assert!(analyze(bits, &ds, &vec![0.0; ds.len() * PER_DEPTH]).is_err());
            assert!(analyze(bits, &ds, &[]).is_err());
        }
        // depth24plus stored as D32 float: the float rule 2^(e - 23) is no constant step.
        let ds = probe_depths(24);
        let float_rule = |z: f64, b: f64| b * 2f64.powi(z.log2().floor() as i32 - 23);
        assert!(analyze(24, &ds, &simulate(24, &ds, float_rule, false)).is_err());
        let w = probe_wgsl(&ds);
        assert!(w.contains("var<private> Z: array<u32, 8>") && w.contains("fn fs_read") && w.contains("texture_depth_2d"));
    }

    #[test]
    fn probe_keeps_the_emulation_on_the_null_adapter() {
        let a = gpu::testing::NullAdapter::default();
        assert_eq!(probe(&a, TextureFormat::Depth16Unorm), None);
        assert!(a.submitted().is_empty());
        assert_eq!(probe(&a, TextureFormat::Depth32Float), None);
    }
}
