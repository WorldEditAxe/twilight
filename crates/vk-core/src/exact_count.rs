//! Exact occlusion queries and fragment shader invocations.
//!
//! WebGPU's occlusion queries only promise zero / non-zero (Dawn's Metal backend reports 1 for any number of samples). A probe
//! ([`gpu::exact_samples::probe_counts`], once per device) tells whether the backend counts; `TWILIGHT_EXACT_SAMPLES=1` / `=0`
//! forces the emulation on / off and `TWILIGHT_PROBE_LOG=1` prints the probe's result. Until the probe answers, queries are
//! emulated (exact everywhere, only slower).
//!
//! * **Precise occlusion queries** (`VK_QUERY_CONTROL_PRECISE_BIT`) on a boolean backend, or when forced: while one is active, the
//!   passes of the subpass get an extra color attachment, the *count attachment* (r16float, the samples of the pass, at the highest
//!   free color slot that fits the pass's bytes per sample), and the draws a pipeline variant whose fragment module writes 1 there
//!   after every discard ([`vk_shader::BindingMap::count_output`]), blended additively (ONE, ONE; red only). Blending happens for the
//!   samples that passed the coverage, the sample mask and the depth and stencil tests, so each sample of the attachment holds how
//!   many times it passed. Every [`FOLD_EVERY`] draws, and when the query ends, a compute pass ([`gpu::exact_samples::sum_wgsl`])
//!   adds every sample into the query's word of the pool's count buffer ([`crate::query::QueryPool::exact`]) and a fresh attachment
//!   (zeroed by WebGPU's lazy initialization) takes its place: f16 counts exactly up to 2048 per sample, and a sample that reached
//!   that flags the query (its result is then reported loudly as possibly short). Non-precise queries keep WebGPU's slots (a
//!   boolean is a valid answer for them).
//! * **Fragment shader invocations** (pipeline statistics), on every backend (occlusion samples are not invocations): the fragment
//!   module of a draw made while such a query is active adds 1 to the device's invocation counter ([`ExactGpu::counter`],
//!   `vk_shader::VK_COUNT_BINDING`) as the shader begins ([`vk_shader::BindingMap::count_invocations`]); the query copies the counter
//!   when it begins and when it ends, and its result is the difference. Draws are counted per pass: a multisampled subpass drawn
//!   sample by sample, or a multiview subpass, counts the invocations of every pass (at least once per covered pixel).
//!
//! Draws that cannot be counted are named on stderr every time (never a silently wrong answer): a precise query whose pass has no
//! color slot or bytes per sample to spare, a fragment shader with an output at the count slot or with dual-source blending, a
//! pipeline whose layout has no storage buffer to spare for the invocation counter.

use std::sync::Mutex;

use gpu::{
    buffer_usage, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindingResource, BindingType, BlendComponent,
    BlendFactor, BlendOperation, BlendState, BindGroupLayoutRef, BufferBindingType, BufferDesc, BufferId, ColorTargetState, ComputePipelineRef, Command, CommandStream, ComputePipelineDesc,
    ProgrammableStage, Resource, SampleType, ShaderModuleDesc, TextureFormat, TextureId, TextureViewId, ViewDimension,
};

use crate::device::Device;
use crate::util::lock;

/// Draws into a count attachment between two folds: a sample holds 2048 passes exactly, so each draw may cover a sample up to 64
/// times. (A sample that reaches 2048 anyway flags the query.)
pub const FOLD_EVERY: u32 = 32;

/// Bytes of the words of one query in a pool's count buffer: the samples counted, a flag (a sample of a count attachment reached
/// 2048: the count may be short), the invocation counter when the query began and when it ended.
pub const QUERY_WORDS: u64 = 4;

/// The format of the count attachment.
pub const COUNT_FORMAT: TextureFormat = TextureFormat::R16Float;

/// What the device keeps for exact counting.
#[derive(Default)]
pub struct ExactGpu {
    counter: Mutex<Option<BufferId>>,
    /// The sum pipelines (single-sampled, multisampled) and their group layouts, kept for the device's life.
    sum: Mutex<[Option<(ComputePipelineRef, BindGroupLayoutRef)>; 2]>,
}

impl Device {
    /// The counter of fragment shader invocations (see the module documentation), made when first needed.
    pub fn invocation_counter(&self) -> BufferId {
        *lock(&self.exact_gpu.counter).get_or_insert_with(|| {
            self.adapter.create_buffer(&BufferDesc { label: "vk fragment invocations", size: 256, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST })
        })
    }

    /// Whether precise occlusion queries begun now are counted by the emulation: forced, or the probe has not found a backend whose
    /// occlusion queries count (starts the probe the first time).
    pub fn exact_samples_emulated(&self) -> bool {
        use gpu::exact_samples::{emulate, forced, probe_counts};
        if let Some(f) = forced() {
            return f;
        }
        emulate(None, probe_counts(&self.adapter))
    }
}

/// The result of an exact query from its words: the samples the count attachments summed, plus the invocations between the copies of
/// the counter (a 32-bit counter that may have wrapped in between).
pub fn query_value(samples: u32, began: u32, ended: u32) -> u64 {
    u64::from(samples) + u64::from(ended.wrapping_sub(began))
}

/// Says on stderr, always (once for each message), that a query's answer may be wrong: exact counting never fails silently.
pub fn loud(msg: &str) {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut said = lock(&SAID);
    if !said.iter().any(|m| m == msg) {
        said.push(msg.to_string());
        eprintln!("vk-core: WARNING: {msg}");
    }
}

/// Bytes a color target of `f` takes of `maxColorAttachmentBytesPerSample`, and its alignment there (WebGPU's render target pixel
/// byte cost; unknown formats count as 16).
pub fn target_cost(f: TextureFormat) -> (u32, u32) {
    use TextureFormat::*;
    match f {
        Rgba8Unorm | Rgba8UnormSrgb | Bgra8Unorm | Bgra8UnormSrgb | Rgba8Snorm => (8, 1),
        Rgb10a2Unorm | Rg11b10Ufloat => (8, 4),
        R8Unorm | R8Snorm | R8Uint | R8Sint => (1, 1),
        Rg8Unorm | Rg8Snorm | Rg8Uint | Rg8Sint => (2, 1),
        Rgba8Uint | Rgba8Sint => (4, 1),
        _ => {
            let b = f.bytes_per_texel();
            if b == 0 || b > 16 {
                (16, 4)
            } else {
                (b, b.min(4))
            }
        }
    }
}

/// The bytes per sample the color targets `colors` (by slot) take.
pub fn bytes_per_sample(colors: &[Option<TextureFormat>]) -> u32 {
    colors.iter().flatten().fold(0u32, |total, &f| {
        let (cost, align) = target_cost(f);
        total.next_multiple_of(align.max(1)) + cost
    })
}

/// The slot of the count attachment of a pass whose color attachments are `colors` (by slot): the highest free one below
/// `max_attachments` (the one least likely to be a fragment output) where the pass still fits in `max_bytes` per sample. `None`: no room.
pub fn count_slot(colors: &[Option<TextureFormat>], max_attachments: u32, max_bytes: u32) -> Option<usize> {
    let max = (max_attachments as usize).min(8);
    let slot = (0..max).rev().find(|&s| colors.get(s).is_none_or(Option::is_none))?;
    let mut with = colors.to_vec();
    if with.len() <= slot {
        with.resize(slot + 1, None);
    }
    with[slot] = Some(COUNT_FORMAT);
    (bytes_per_sample(&with) <= max_bytes).then_some(slot)
}

/// The target state of the count attachment: additive, red only.
pub fn count_target_state() -> ColorTargetState {
    let add = BlendComponent { operation: BlendOperation::Add, src_factor: BlendFactor::One, dst_factor: BlendFactor::One };
    ColorTargetState { format: COUNT_FORMAT, blend: Some(BlendState { color: add, alpha: add }), write_mask: 1 }
}

/// The fragment module of a count variant of a draw without a fragment shader of its own (none, or the empty one of the depth and
/// stencil updates ahead of a shader with early tests): it writes the count attachment at `slot` and nothing else.
pub fn bare_count_wgsl(slot: u32) -> String {
    format!(
        "struct VkCountOut {{ @location({slot}) vk_cnt: vec4<f32> }}\n@fragment\nfn {}() -> VkCountOut {{\n  var o: VkCountOut;\n  o.vk_cnt = vec4<f32>(1.0f);\n  return o;\n}}\n",
        vk_shader::ENTRY_POINT
    )
}

/// A count attachment of an exact occlusion query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CountTexture {
    pub texture: TextureId,
    pub view: TextureViewId,
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    /// A pass drew into it since it was made (else it holds nothing to add).
    pub used: bool,
}

/// Adds every sample of `tex` into word `word` of `dst` (and flags word `word + 1` if a sample reached 2048), in a compute pass of
/// the stream (the open pass ends).
pub fn record_sum(dev: &Device, stream: &mut CommandStream, tex: &CountTexture, dst: BufferId, word: u32) {
    let a = &dev.adapter;
    let ms = tex.samples > 1;
    let (pipeline, bgl) = lock(&dev.exact_gpu.sum)[usize::from(ms)]
        .get_or_insert_with(|| {
            let bgl = dev.cache.bind_group_layout(
                a,
                &BindGroupLayoutDesc {
                    entries: vec![
                        BindGroupLayoutEntry {
                            binding: 0,
                            visibility: gpu::shader_stage::COMPUTE,
                            ty: BindingType::Texture { sample_type: SampleType::UnfilterableFloat, view_dimension: ViewDimension::D2, multisampled: ms },
                        },
                        BindGroupLayoutEntry { binding: 1, visibility: gpu::shader_stage::COMPUTE, ty: BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 } },
                        BindGroupLayoutEntry { binding: 2, visibility: gpu::shader_stage::COMPUTE, ty: BindingType::Buffer { ty: BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: 16 } },
                    ],
                },
            );
            let layout = dev.cache.pipeline_layout(a, std::slice::from_ref(&bgl));
            let module = dev.cache.shader_module(a, &ShaderModuleDesc { label: "vk sample count sum".into(), wgsl: gpu::exact_samples::sum_wgsl(ms) });
            let desc = ComputePipelineDesc { label: "vk sample count sum".into(), layout: layout.id(), compute: ProgrammableStage { module: module.id(), entry_point: "main".into() } };
            (dev.cache.compute_pipeline(a, &desc, &layout, &module), bgl)
        })
        .clone();
    let at: Vec<u8> = [word, 0, 0, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    stream.end_pass();
    let (ubuf, uoff) = stream.stage(&at, 256);
    let group = a.create_bind_group(&BindGroupDesc {
        layout: bgl.id(),
        entries: vec![
            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(tex.view) },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: dst, offset: 0, size: None } },
            BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: ubuf, offset: uoff, size: Some(16) } },
        ],
    });
    stream.release_after_submit(Resource::BindGroup(group));
    stream.begin_compute_pass();
    stream.pass_command(Command::SetComputePipeline(pipeline.id()));
    stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
    stream.pass_command(Command::Dispatch { x: tex.height.div_ceil(64), y: 1, z: 1 });
    stream.end_pass();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_count_slot_is_the_highest_free_one_that_fits() {
        use TextureFormat::*;
        assert_eq!(count_slot(&[], 8, 32), Some(7));
        assert_eq!(count_slot(&[Some(Rgba8Unorm)], 8, 32), Some(7));
        // Every slot taken: none.
        assert_eq!(count_slot(&[Some(R8Unorm); 8], 8, 32), None);
        // A gap is used when the slots above are taken.
        let mut c = vec![Some(R8Unorm); 8];
        c[3] = None;
        assert_eq!(count_slot(&c, 8, 32), Some(3));
        // Bytes per sample: two rgba32float targets take the 32 bytes of the base limits.
        assert_eq!(count_slot(&[Some(Rgba32Float), Some(Rgba32Float)], 8, 32), None);
        assert_eq!(count_slot(&[Some(Rgba32Float), Some(Rgba16Float)], 8, 32), Some(7));
        assert_eq!(count_slot(&[Some(Rgba32Float), Some(Rgba16Float), Some(Rgba16Float)], 8, 32), None);
        // A device of 4 attachments.
        assert_eq!(count_slot(&[], 4, 32), Some(3));
    }

    #[test]
    fn the_result_adds_the_samples_and_the_invocations_between_the_copies() {
        assert_eq!(query_value(2048, 0, 0), 2048);
        assert_eq!(query_value(0, 100, 4196), 4096);
        // (The counter wrapped between the copies.)
        assert_eq!(query_value(0, u32::MAX - 9, 4086), 4096);
    }

    #[test]
    fn bytes_per_sample_follow_webgpu() {
        use TextureFormat::*;
        assert_eq!(target_cost(Rgba8Unorm), (8, 1));
        assert_eq!(target_cost(R16Float), (2, 2));
        assert_eq!(target_cost(R32Float), (4, 4));
        assert_eq!(target_cost(Rgba32Float), (16, 4));
        assert_eq!(bytes_per_sample(&[Some(R8Unorm), Some(R32Float)]), 8);
        assert_eq!(bytes_per_sample(&[Some(R8Unorm), None, Some(R16Float)]), 4);
    }

    #[test]
    fn the_count_target_adds_red_only() {
        let t = count_target_state();
        assert_eq!((t.format, t.write_mask), (TextureFormat::R16Float, 1));
        let b = t.blend.unwrap();
        assert_eq!((b.color.src_factor, b.color.dst_factor, b.color.operation), (BlendFactor::One, BlendFactor::One, BlendOperation::Add));
        let w = bare_count_wgsl(6);
        assert!(w.contains("@location(6) vk_cnt: vec4<f32>") && w.contains(&format!("fn {}()", vk_shader::ENTRY_POINT)), "{w}");
    }
}
