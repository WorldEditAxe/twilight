//! Exact sample counts on WebGPU backends whose occlusion queries are booleans (WebGPU only promises zero / non-zero: Dawn's
//! Metal backend reports 1 for any number of samples). Used by the Vulkan engine (`vk-core`'s exact occlusion queries); the GL
//! engine keeps an equivalent copy in `gl-core`'s `queries::exact_samples`.
//!
//! * The probe ([`probe_counts`]): once per adapter, a 4x4 quad (16 samples) is drawn with an occlusion query in a submission of
//!   its own; a result of 16 means the backend counts. Until the readback arrives the answer is `None` (callers count exactly then).
//! * [`forced`]: `TWILIGHT_EXACT_SAMPLES=1` / `=0` forces the emulation on / off; `TWILIGHT_PROBE_LOG=1` prints the probe's result.
//! * [`sum_wgsl`]: the compute shader that adds up a sample count attachment (r16float, 1 per sample that passed, blended
//!   additively) into a `u32` of a storage buffer, and flags a sample that reached 2048 (past it, f16 no longer counts by 1).

use std::sync::{Arc, Mutex};

use crate::{
    buffer_usage, texture_usage, ColorAttachment, ColorTargetState, Command, CommandList, Extent3d, LoadOp, MultisampleState,
    PipelineLayoutDesc, PrimitiveState, ProgrammableStage, QueryKind, QuerySetDesc, ReadSource, Readback, RenderPassDesc,
    RenderPipelineDesc, Resource, ShaderModuleDesc, SharedAdapter, TextureDesc, TextureDimension, TextureFormat, TextureViewDesc,
};

/// What the probe found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Counting,
    Boolean,
}

enum Probe {
    Pending(Readback),
    Done(Backend),
}

/// The probes, by adapter.
static PROBES: Mutex<Vec<(usize, Probe)>> = Mutex::new(Vec::new());

/// The samples the probe's quad covers.
pub const PROBE_SAMPLES: u64 = 16;

/// The most a sample of a count attachment holds exactly (f16 counts by 1 up to 2048).
pub const F16_EXACT: u32 = 2048;

/// Prints `msg` when `TWILIGHT_PROBE_LOG` is set (and not `0`).
pub fn probe_log(msg: &str) {
    if std::env::var_os("TWILIGHT_PROBE_LOG").is_some_and(|v| v != "0") {
        eprintln!("Twilight probe: {msg}");
    }
}

/// `TWILIGHT_EXACT_SAMPLES`: `Some(true)` forces the emulation, `Some(false)` turns it off.
pub fn forced() -> Option<bool> {
    static F: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    *F.get_or_init(|| parse_forced(std::env::var("TWILIGHT_EXACT_SAMPLES").ok().as_deref()))
}

/// The meaning of a value of `TWILIGHT_EXACT_SAMPLES`.
pub fn parse_forced(v: Option<&str>) -> Option<bool> {
    v.map(|v| v != "0")
}

/// Whether sample counts are emulated, given what was forced and what the probe found (`None`: no answer yet, which emulates: exact
/// is never wrong, only slower).
pub fn emulate(forced: Option<bool>, probe: Option<Backend>) -> bool {
    forced.unwrap_or(probe != Some(Backend::Counting))
}

/// Whether the backend's occlusion queries count (`None`: the probe has not answered yet; it is started the first time).
pub fn probe_counts(adapter: &SharedAdapter) -> Option<Backend> {
    let key = Arc::as_ptr(adapter) as *const () as usize;
    let mut probes = PROBES.lock().unwrap_or_else(|e| e.into_inner());
    let i = match probes.iter().position(|p| p.0 == key) {
        Some(i) => i,
        None => {
            let rb = start_probe(adapter);
            probe_log("occlusion query probe started (sample counts are emulated until it answers)");
            probes.push((key, Probe::Pending(rb)));
            probes.len() - 1
        }
    };
    match probes[i].1 {
        Probe::Done(b) => Some(b),
        Probe::Pending(rb) => {
            if !adapter.poll(rb.future) {
                return None;
            }
            let data = adapter.take_readback(rb.id).unwrap_or_default();
            adapter.release_future(rb.future);
            let n = data.get(..8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap_or([0; 8])));
            let b = if n == PROBE_SAMPLES { Backend::Counting } else { Backend::Boolean };
            probe_log(&format!(
                "occlusion queries {} ({n} for {PROBE_SAMPLES} samples){}",
                if b == Backend::Counting { "count samples" } else { "are booleans" },
                if b == Backend::Boolean { ": precise occlusion queries are counted by the emulation" } else { "" }
            ));
            probes[i].1 = Probe::Done(b);
            Some(b)
        }
    }
}

const PROBE_WGSL: &str = r#"
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i & 2u) * 2.0 - 1.0);
    return vec4<f32>(p, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }
"#;

/// Draws the probe's quad (4x4 samples, every one passing) with an occlusion query, in a submission of its own, and starts the
/// readback of the result.
fn start_probe(a: &SharedAdapter) -> Readback {
    let tex = a.create_texture(&TextureDesc {
        label: "Twilight occlusion probe",
        size: Extent3d::d2(4, 4),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba8Unorm,
        usage: texture_usage::RENDER_ATTACHMENT,
        view_formats: Vec::new(),
    });
    let view = a.create_texture_view(tex, &TextureViewDesc::default());
    let module = a.create_shader_module(&ShaderModuleDesc { label: "Twilight occlusion probe".into(), wgsl: PROBE_WGSL.into() });
    let layout = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: Vec::new() });
    let pipeline = a.create_render_pipeline(&RenderPipelineDesc {
        label: "Twilight occlusion probe".into(),
        layout,
        vertex: ProgrammableStage { module, entry_point: "vs".into() },
        vertex_buffers: Vec::new(),
        fragment: Some(ProgrammableStage { module, entry_point: "fs".into() }),
        targets: vec![Some(ColorTargetState { format: TextureFormat::Rgba8Unorm, blend: None, write_mask: 0xF })],
        primitive: PrimitiveState::default(),
        depth_stencil: None,
        multisample: MultisampleState::default(),
    });
    let set = a.create_query_set(&QuerySetDesc { label: "Twilight occlusion probe", kind: QueryKind::Occlusion, count: 1 });
    let buffer = a.create_buffer(&crate::BufferDesc { label: "Twilight occlusion probe", size: 256, usage: buffer_usage::QUERY_RESOLVE | buffer_usage::COPY_SRC });
    let pass = RenderPassDesc {
        color: vec![Some(ColorAttachment { view, resolve_target: None, depth_slice: None, load: LoadOp::Clear([0.0; 4]), store: true })],
        depth_stencil: None,
        occlusion_query_set: Some(set),
    };
    a.submit(CommandList {
        writes: Vec::new(),
        commands: vec![
            Command::BeginRenderPass(pass),
            Command::SetRenderPipeline(pipeline),
            Command::BeginOcclusionQuery(0),
            Command::Draw { vertex_count: 3, instance_count: 1, first_vertex: 0, first_instance: 0 },
            Command::EndOcclusionQuery,
            Command::EndRenderPass,
            Command::ResolveQuerySet { set, first: 0, count: 1, dst: buffer, dst_offset: 0 },
        ],
    });
    let rb = a.readback(&ReadSource::Buffer { buffer, offset: 0, size: 8 });
    for r in [
        Resource::Buffer(buffer),
        Resource::QuerySet(set),
        Resource::RenderPipeline(pipeline),
        Resource::PipelineLayout(layout),
        Resource::ShaderModule(module),
        Resource::TextureView(view),
        Resource::Texture(tex),
    ] {
        a.release(r);
    }
    rb
}

/// The sum shader of a count attachment: one invocation per row adds every sample of it (counts are whole numbers in f16) to
/// `sum[at.x]`, and sets `sum[at.x + 1]` when a sample reached [`F16_EXACT`] (its count may be short). Bindings: 0 the count
/// attachment (a `texture_2d<f32>`, or multisampled when `ms`), 1 the storage buffer of the sums (`array<atomic<u32>>`), 2 a uniform
/// `vec4<u32>` whose `x` is the word of the sum.
pub fn sum_wgsl(ms: bool) -> String {
    let (ty, load) = if ms {
        ("texture_multisampled_2d<f32>", "for (var s = 0u; s < textureNumSamples(cnt); s = s + 1u) { let v = textureLoad(cnt, vec2<u32>(x, y), s).r; n = n + u32(round(v)); big = big || v >= LIMIT; }")
    } else {
        ("texture_2d<f32>", "let v = textureLoad(cnt, vec2<u32>(x, y), 0).r; n = n + u32(round(v)); big = big || v >= LIMIT;")
    };
    format!(
        r#"
const LIMIT: f32 = {F16_EXACT}.0;
@group(0) @binding(0) var cnt: {ty};
@group(0) @binding(1) var<storage, read_write> sum: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> at: vec4<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let dims = textureDimensions(cnt);
    let y = id.x;
    if (y >= dims.y) {{ return; }}
    var n = 0u;
    var big = false;
    for (var x = 0u; x < dims.x; x = x + 1u) {{ {load} }}
    if (n != 0u) {{ atomicAdd(&sum[at.x], n); }}
    if (big) {{ atomicOr(&sum[at.x + 1u], 1u); }}
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_emulation_is_on_unless_the_backend_counts_or_it_is_forced_off() {
        assert!(emulate(None, None), "no answer yet: exact");
        assert!(emulate(None, Some(Backend::Boolean)));
        assert!(!emulate(None, Some(Backend::Counting)));
        assert!(emulate(Some(true), Some(Backend::Counting)));
        assert!(!emulate(Some(false), Some(Backend::Boolean)));
        assert_eq!(parse_forced(Some("1")), Some(true));
        assert_eq!(parse_forced(Some("0")), Some(false));
        assert_eq!(parse_forced(None), None);
    }

    #[test]
    fn the_probe_of_a_backend_that_reports_zero_finds_booleans() {
        // (The null adapter's readbacks complete at once, with zeros: not the 16 samples of the quad.)
        let a: SharedAdapter = Arc::new(crate::testing::NullAdapter::default());
        assert_eq!(probe_counts(&a), Some(Backend::Boolean));
        assert_eq!(probe_counts(&a), Some(Backend::Boolean), "probed once");
    }

    #[test]
    fn the_sum_shader_reads_every_sample_and_flags_saturation() {
        assert!(sum_wgsl(true).contains("textureNumSamples") && !sum_wgsl(false).contains("textureNumSamples"));
        assert!(sum_wgsl(false).contains("const LIMIT: f32 = 2048.0;") && sum_wgsl(false).contains("atomicOr(&sum[at.x + 1u], 1u)"));
    }
}
