//! Byte-granular buffer copies on the GPU: WebGPU buffer copies need 4-byte alignment, so unaligned ranges are
//! merged into the destination words by a compute shader (the TS engine's `gpuByteCopy`).

use gpu::{
    shader_stage, BindGroupDesc, BindGroupEntry, BindGroupLayoutDesc, BindGroupLayoutEntry, BindingResource,
    BindingType, BufferBindingType, BufferId, Command, CommandStream, ComputePipelineDesc, ComputePipelineId,
    PipelineLayoutDesc, ProgrammableStage, Resource, ShaderModuleDesc, SharedAdapter,
};

use gpu::BindGroupLayoutId;

/// Workgroup size of the shader.
const WORKGROUP: u64 = 64;
/// Words one dispatch covers (`maxComputeWorkgroupsPerDimension` is 65535 at least).
const CHUNK: u64 = WORKGROUP * 65535;

const BODY: &str = "
@group(0) @binding(0) var<storage, read> s: array<u32>;
@group(0) @binding(1) var<storage, read_write> d: array<u32>;
struct P { dstOff: u32, size: u32, srcOff: u32, words: u32, base: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.base + g.x;
  if (n >= p.words) { return; }
  let w = (p.dstOff >> 2u) + n;
  var v = d[w];
  for (var k = 0u; k < 4u; k++) {
    let i = w * 4u + k;
    if (i >= p.dstOff && i - p.dstOff < p.size) {
      let si = i - p.dstOff + p.srcOff;
      let b = (s[si >> 2u] >> ((si & 3u) * 8u)) & 0xffu;
      v = (v & ~(0xffu << (k * 8u))) | (b << (k * 8u));
    }
  }
  d[w] = v;
}";

#[derive(Debug)]
struct Pipeline {
    resources: [Resource; 3],
    pipeline: ComputePipelineId,
    bgl: BindGroupLayoutId,
}

/// The byte copy pipeline of a context (created at first use).
#[derive(Debug, Default)]
pub(crate) struct ByteCopy {
    pipeline: Option<Pipeline>,
}

/// The WGSL of the byte copy module.
pub(crate) fn wgsl() -> String {
    gl_shader::tag_wgsl!(
        "compute pass of the GPU byte copy: WebGPU buffer copies need 4-byte alignment, so an unaligned byte range is merged into the \
         destination words of a storage buffer by this shader.",
        BODY
    )
}

fn pipeline<'a>(adapter: &SharedAdapter, bc: &'a mut ByteCopy) -> &'a Pipeline {
    bc.pipeline.get_or_insert_with(|| {
        let module = adapter.create_shader_module(&ShaderModuleDesc { label: "Twilight byte copy".into(), wgsl: wgsl() });
        let entry = |binding: u32, ty: BufferBindingType| BindGroupLayoutEntry {
            binding,
            visibility: shader_stage::COMPUTE,
            ty: BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: 0 },
        };
        let bgl = adapter.create_bind_group_layout(&BindGroupLayoutDesc {
            entries: vec![
                entry(0, BufferBindingType::ReadOnlyStorage),
                entry(1, BufferBindingType::Storage),
                entry(2, BufferBindingType::Uniform),
            ],
        });
        let layout = adapter.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![bgl] });
        let pipeline = adapter.create_compute_pipeline(&ComputePipelineDesc {
            label: "Twilight byte copy".into(),
            layout,
            compute: ProgrammableStage { module, entry_point: "main".into() },
        });
        Pipeline {
            resources: [Resource::ShaderModule(module), Resource::PipelineLayout(layout), Resource::ComputePipeline(pipeline)],
            pipeline,
            bgl,
        }
    })
}

/// Copies `size` bytes from `src` into `dst` (each a buffer and a byte offset, any alignment) in stream order.
/// `src` must be a storage-capable buffer other than `dst` whose size is a multiple of 4 and which holds the
/// source bytes' covering words; `dst` is a GL buffer (its allocated size is a multiple of 16).
pub(super) fn byte_copy(
    stream: &mut CommandStream,
    adapter: &SharedAdapter,
    bc: &mut ByteCopy,
    (src, src_offset): (BufferId, u64),
    (dst, dst_offset): (BufferId, u64),
    size: u64,
) {
    if size == 0 {
        return;
    }
    let (pipe, bgl) = {
        let p = pipeline(adapter, bc);
        (p.pipeline, p.bgl)
    };
    let words = ((dst_offset + size + 3) >> 2) - (dst_offset >> 2);
    let mut base = 0u64;
    while base < words {
        let params: [u32; 8] = [dst_offset as u32, size as u32, src_offset as u32, words as u32, base as u32, 0, 0, 0];
        let mut bytes = Vec::with_capacity(32);
        params.iter().for_each(|w| bytes.extend_from_slice(&w.to_le_bytes()));
        // The uniform binding needs the minimum uniform offset alignment.
        let align = adapter.limits().min_uniform_buffer_offset_alignment.max(4) as usize;
        let (pbuf, poff) = stream.stage(&bytes, align);
        let group = adapter.create_bind_group(&BindGroupDesc {
            layout: bgl,
            entries: vec![
                BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: src, offset: 0, size: None } },
                BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: dst, offset: 0, size: None } },
                BindGroupEntry { binding: 2, resource: BindingResource::Buffer { buffer: pbuf, offset: poff, size: Some(32) } },
            ],
        });
        stream.begin_compute_pass();
        stream.pass_command(Command::SetComputePipeline(pipe));
        stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        let n = (words - base).min(CHUNK);
        stream.pass_command(Command::Dispatch { x: n.div_ceil(WORKGROUP) as u32, y: 1, z: 1 });
        stream.release_after_submit(Resource::BindGroup(group));
        base += CHUNK;
    }
}

/// Releases the pipeline objects (after the recorded work is submitted).
pub(super) fn release(stream: &mut CommandStream, bc: &mut ByteCopy) {
    if let Some(p) = bc.pipeline.take() {
        for r in p.resources {
            stream.release_after_submit(r);
        }
        stream.release_after_submit(Resource::BindGroupLayout(p.bgl));
    }
}
