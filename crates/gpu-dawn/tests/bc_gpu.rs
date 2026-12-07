//! BC6H / BC7: the CPU decoders of gl-core against the GPU's hardware decode (a compute pass that `textureLoad`s the
//! BC texture into a storage buffer). Needs a device with texture-compression-bc (the build server's NVIDIA GPU).
//! BC7 is compared as unorm8, BC6H bit-exactly as float values (texels whose half float is Inf / NaN are skipped).

use gl_core::formats::bptc::{decode_bc6h_block, decode_bc7_block};
use gpu::*;
use gpu_dawn::{DawnAdapter, DawnOptions};

const BLOCKS_W: u32 = 64;
const BLOCKS_H: u32 = 64;
const W: u32 = BLOCKS_W * 4;
const H: u32 = BLOCKS_H * 4;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
}

const SHADER: &str = "
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> o: array<vec4<f32>>;
@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  o[id.y * 256u + id.x] = textureLoad(t, vec2<i32>(id.xy), 0);
}
";

/// Decodes the blocks (64 x 64 of them) on the GPU into RGBA f32 texels (W x H).
fn gpu_decode(a: &DawnAdapter, format: TextureFormat, blocks: &[u8]) -> Vec<f32> {
    assert_eq!(blocks.len(), (BLOCKS_W * BLOCKS_H * 16) as usize);
    let tex = a.create_texture(&TextureDesc {
        label: "bc",
        size: Extent3d::d2(W, H),
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: texture_usage::TEXTURE_BINDING | texture_usage::COPY_DST,
        view_formats: vec![],
    });
    let view = a.create_texture_view(tex, &TextureViewDesc::default());
    let src = a.create_buffer(&BufferDesc { label: "src", size: blocks.len() as u64, usage: buffer_usage::COPY_SRC | buffer_usage::COPY_DST });
    let out_size = (W * H * 16) as u64;
    let out = a.create_buffer(&BufferDesc { label: "out", size: out_size, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC });
    a.write_buffer(src, 0, blocks);
    let layout = a.create_bind_group_layout(&BindGroupLayoutDesc {
        entries: vec![
            BindGroupLayoutEntry {
                binding: 0,
                visibility: shader_stage::COMPUTE,
                ty: BindingType::Texture { sample_type: SampleType::Float, view_dimension: ViewDimension::D2, multisampled: false },
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: shader_stage::COMPUTE,
                ty: BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
            },
        ],
    });
    let pl = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![layout] });
    let module = a.create_shader_module(&ShaderModuleDesc { label: "dec".into(), wgsl: SHADER.into() });
    let pipe = a.create_compute_pipeline(&ComputePipelineDesc {
        label: "dec".into(),
        layout: pl,
        compute: ProgrammableStage { module, entry_point: "main".into() },
    });
    let bg = a.create_bind_group(&BindGroupDesc {
        layout,
        entries: vec![
            BindGroupEntry { binding: 0, resource: BindingResource::TextureView(view) },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: out, offset: 0, size: None } },
        ],
    });
    a.submit(CommandList {
        writes: vec![],
        commands: vec![
            Command::CopyBufferToTexture {
                src: BufferCopy { buffer: src, offset: 0, bytes_per_row: BLOCKS_W * 16, rows_per_image: BLOCKS_H },
                dst: TextureCopy { texture: tex, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All },
                size: Extent3d::d2(W, H),
            },
            Command::BeginComputePass,
            Command::SetComputePipeline(pipe),
            Command::SetBindGroup { index: 0, group: bg, dynamic_offsets: vec![] },
            Command::Dispatch { x: W / 8, y: H / 8, z: 1 },
            Command::EndComputePass,
        ],
    });
    let rb = a.readback(&ReadSource::Buffer { buffer: out, offset: 0, size: out_size });
    assert_eq!(a.wait(rb.future, u64::MAX), WaitResult::Completed);
    let bytes = a.take_readback(rb.id).expect("readback");
    assert!(a.take_errors().is_empty());
    a.release(Resource::Texture(tex));
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn adapter() -> Option<DawnAdapter> {
    let a = match DawnAdapter::new(&DawnOptions::default()) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("skipped: no Dawn adapter ({e})");
            return None;
        }
    };
    if !a.features().has(Feature::TextureCompressionBc) {
        eprintln!("skipped: no texture-compression-bc");
        return None;
    }
    Some(a)
}

fn bc7_mode(b: u8) -> i32 {
    (0..8).find(|i| b & (1 << i) != 0).unwrap_or(-1)
}

/// Mode of a BC6H block as the decoder numbers it (-1 reserved).
fn bc6_mode(b0: u8) -> i32 {
    if matches!(b0 & 0x1f, 0x13 | 0x17 | 0x1b | 0x1f) {
        return -1;
    }
    match b0 & 3 {
        0 => 0,
        1 => 1,
        2 => 2 + i32::from((b0 >> 2) & 7),
        _ => 10 + i32::from((b0 >> 2) & 7),
    }
}

fn bc6_low5(mode: usize) -> u8 {
    match mode {
        0 => 0,
        1 => 1,
        2..=9 => 2 | (((mode - 2) as u8) << 2),
        _ => 3 | (((mode - 10) as u8) << 2),
    }
}

/// Random blocks, balanced over the modes; the first round has all-zero blocks (BC7 invalid, BC6H mode 0) and a
/// reserved BC6H code every 64th block.
fn gen_blocks(rng: &mut Rng, bc7: bool, round: usize) -> Vec<u8> {
    let n = (BLOCKS_W * BLOCKS_H) as usize;
    let mut v = vec![0u8; n * 16];
    for (i, blk) in v.chunks_exact_mut(16).enumerate() {
        for b in blk.iter_mut() {
            *b = rng.next() as u8;
        }
        let r = i + round;
        if bc7 {
            let m = r % 8;
            blk[0] = (blk[0] & !(((1u16 << (m + 1)) - 1) as u8)) | (1 << m);
        } else {
            blk[0] = (blk[0] & 0xe0) | bc6_low5(r % 14);
        }
        if round == 0 && i % 64 == 63 {
            if bc7 {
                blk.iter_mut().for_each(|b| *b = 0);
            } else {
                blk[0] |= 0x13;
            }
        }
    }
    v
}

#[test]
fn bc7_cpu_vs_hardware() {
    let Some(a) = adapter() else { return };
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut total = 0usize;
    let mut bad = [0usize; 9];
    let mut seen = [0usize; 9];
    for round in 0..4 {
        let blocks = gen_blocks(&mut rng, true, round);
        let gpu = gpu_decode(&a, TextureFormat::Bc7RgbaUnorm, &blocks);
        let mut cpu = vec![0f32; (W * H * 4) as usize];
        for by in 0..BLOCKS_H as usize {
            for bx in 0..BLOCKS_W as usize {
                let o = (by * BLOCKS_W as usize + bx) * 16;
                decode_bc7_block(&blocks, o, &mut cpu, W as usize, bx * 4, by * 4);
                let mode = (bc7_mode(blocks[o]) + 1) as usize;
                seen[mode] += 1;
                total += 1;
                let mut mism = false;
                for t in 0..16 {
                    let p = ((by * 4 + (t >> 2)) * W as usize + bx * 4 + (t & 3)) * 4;
                    for k in 0..4 {
                        let (c, g) = ((cpu[p + k] * 255.0).round() as i32, (gpu[p + k] * 255.0).round() as i32);
                        if c != g {
                            if !mism && bad[mode] < 3 {
                                eprintln!("bc7 mode {} block ({bx},{by}) texel {t} comp {k}: cpu {c} gpu {g} (raw gpu {})", mode as i32 - 1, gpu[p + k]);
                            }
                            mism = true;
                        }
                    }
                }
                if mism {
                    bad[mode] += 1;
                }
            }
        }
    }
    eprintln!("bc7: {total} blocks; per mode (index 0 = invalid) seen {seen:?} mismatching {bad:?}");
    assert_eq!(bad.iter().sum::<usize>(), 0, "bc7 mismatches");
}

fn bc6h(signed: bool) {
    let Some(a) = adapter() else { return };
    let mut rng = Rng(0xD1B54A32D192ED03 ^ u64::from(signed));
    let format = if signed { TextureFormat::Bc6hRgbFloat } else { TextureFormat::Bc6hRgbUfloat };
    let mut total = 0usize;
    let mut bad = [0usize; 15];
    let mut seen = [0usize; 15];
    let mut skipped = 0usize;
    for round in 0..4 {
        let blocks = gen_blocks(&mut rng, false, round);
        let gpu = gpu_decode(&a, format, &blocks);
        let mut cpu = vec![0f32; (W * H * 4) as usize];
        for by in 0..BLOCKS_H as usize {
            for bx in 0..BLOCKS_W as usize {
                let o = (by * BLOCKS_W as usize + bx) * 16;
                decode_bc6h_block(&blocks, o, signed, &mut cpu, W as usize, bx * 4, by * 4);
                let mode = (bc6_mode(blocks[o]) + 1) as usize;
                seen[mode] += 1;
                total += 1;
                let mut mism = false;
                for t in 0..16 {
                    let p = ((by * 4 + (t >> 2)) * W as usize + bx * 4 + (t & 3)) * 4;
                    for k in 0..3 {
                        let (c, g) = (cpu[p + k], gpu[p + k]);
                        if !c.is_finite() {
                            skipped += 1;
                            continue;
                        }
                        if c != g {
                            if !mism && bad[mode] < 3 {
                                eprintln!(
                                    "bc6h(signed={signed}) mode {} block ({bx},{by}) texel {t} comp {k}: cpu {c} ({:#x}) gpu {g} ({:#x})",
                                    mode as i32 - 1,
                                    c.to_bits(),
                                    g.to_bits()
                                );
                            }
                            mism = true;
                        }
                    }
                    if gpu[p + 3] != 1.0 {
                        mism = true;
                    }
                }
                if mism {
                    bad[mode] += 1;
                }
            }
        }
    }
    eprintln!("bc6h signed={signed}: {total} blocks; per mode (0 = reserved) seen {seen:?} mismatching {bad:?}; non-finite texels skipped {skipped}");
    assert_eq!(bad.iter().sum::<usize>(), 0, "bc6h mismatches");
}

#[test]
fn bc6h_unsigned_cpu_vs_hardware() {
    bc6h(false);
}

#[test]
fn bc6h_signed_cpu_vs_hardware() {
    bc6h(true);
}
