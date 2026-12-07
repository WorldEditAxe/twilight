//! The rounding to half precision the SPIR-V front end writes (`spvF16`), on the GPU: against a reference made on the CPU
//! (the cases where a rounding goes wrong: every half, the middle between it and the next, and the single floats beside the
//! middle, the denormal range, the overflow limit, a million random bit patterns), and, over every one of the 2^32 bit
//! patterns, against the rounding it replaced. Needs a Dawn adapter; the exhaustive part takes a minute.

use gl_shader::spirv::frontend::narrow::F16_ROUND;
use gpu::*;
use gpu_dawn::{DawnAdapter, DawnOptions};

/// The rounding the front end wrote before (all integer arithmetic on the bits), under another name.
const OLD: &str = "fn spvF16Old(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  let s = b & 0x80000000u;
  let a = b & 0x7fffffffu;
  let m = (a & 0x7fffffu) | 0x800000u;
  let sh = 126u - (a >> 23u);
  let q = m >> sh;
  let rem = m & ((1u << sh) - 1u);
  let hf = 1u << (sh - 1u);
  let rs = f32(q + select(0u, 1u, rem > hf || (rem == hf && (q & 1u) == 1u))) * 5.9604644775390625e-8;
  var r = bitcast<f32>(s | ((a + 0xfffu + ((a >> 13u) & 1u)) & 0xffffe000u));
  r = select(r, select(rs, -rs, s != 0u), a < 0x38800000u);
  r = select(r, bitcast<f32>(s), a <= 0x33000000u);
  r = select(r, bitcast<f32>(s | 0x7f800000u), a >= 0x477ff000u);
  return select(r, x, a >= 0x7f800000u);
}";

/// `table[i]` rounded by `spvF16`, into `out[i]`.
const TABLE: &str = "
@group(0) @binding(0) var<storage, read> table: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = id.x + id.y * 65535u * 64u;
  if (i < arrayLength(&table)) {
    out[i] = bitcast<u32>(spvF16(bitcast<f32>(table[i])));
  }
}
";

/// Every pattern from `p[0]` for `p[1]` threads' worth (16 each, the threads a stride apart): the ones the two roundings give
/// different results for are counted in `bad[0]`, the first eight kept in `bad[1..]`.
const EXHAUSTIVE: &str = "
@group(0) @binding(0) var<storage, read> p: array<u32>;
@group(0) @binding(1) var<storage, read_write> bad: array<atomic<u32>>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let t = id.x + id.y * 32768u * 64u;
  for (var j = 0u; j < 16u; j++) {
    let v = p[0] + t + j * 4194304u;
    let x = bitcast<f32>(v);
    if (bitcast<u32>(spvF16(x)) != bitcast<u32>(spvF16Ref(x))) {
      let k = atomicAdd(&bad[0], 1u);
      if (k < 8u) { atomicStore(&bad[1u + k], v); }
    }
  }
}
";

/// The half precision value nearest to `x` (ties to even), as the standard says, made with exact arithmetic on doubles.
fn reference(x: f32) -> f32 {
    if x.is_nan() || x.is_infinite() {
        return x;
    }
    let v = f64::from(x).abs();
    if v == 0.0 {
        return x;
    }
    let e = ((v.to_bits() >> 52) & 0x7ff) as i32 - 1023;
    let q = (e - 10).max(-24);
    let n = (v * 2f64.powi(-q)).round_ties_even();
    let r = n * 2f64.powi(q);
    let r = if r > 65504.0 { f64::INFINITY } else { r };
    if x.is_sign_negative() { -(r as f32) } else { r as f32 }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
}

fn adapter() -> Option<DawnAdapter> {
    match DawnAdapter::new(&DawnOptions::default()) {
        Ok(a) => Some(a),
        Err(e) => {
            eprintln!("skipped: no Dawn adapter ({e})");
            None
        }
    }
}

fn layout(a: &DawnAdapter) -> (BindGroupLayoutId, PipelineLayoutId) {
    let entry = |binding, ty| BindGroupLayoutEntry {
        binding,
        visibility: shader_stage::COMPUTE,
        ty: BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: 0 },
    };
    let l = a.create_bind_group_layout(&BindGroupLayoutDesc { entries: vec![entry(0, BufferBindingType::ReadOnlyStorage), entry(1, BufferBindingType::Storage)] });
    let pl = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![l] });
    (l, pl)
}

fn pipeline(a: &DawnAdapter, pl: PipelineLayoutId, wgsl: String) -> ComputePipelineId {
    let module = a.create_shader_module(&ShaderModuleDesc { label: "f16".into(), wgsl });
    a.create_compute_pipeline(&ComputePipelineDesc { label: "f16".into(), layout: pl, compute: ProgrammableStage { module, entry_point: "main".into() } })
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn read(a: &DawnAdapter, buffer: BufferId, size: u64) -> Vec<u32> {
    let rb = a.readback(&ReadSource::Buffer { buffer, offset: 0, size });
    assert_eq!(a.wait(rb.future, u64::MAX), WaitResult::Completed);
    let bytes = a.take_readback(rb.id).expect("readback");
    assert!(a.take_errors().is_empty());
    words(&bytes)
}

#[test]
fn matches_the_reference() {
    let Some(a) = adapter() else { return };
    let mut table: Vec<u32> = Vec::new();
    // Every half, the middle between it and the next one, and the single floats on either side of the middle.
    for h in 0u32..0x7c00 {
        let lo = reference_of_half(h);
        let hi = reference_of_half(h + 1);
        let mid = ((f64::from(lo) + f64::from(hi)) / 2.0) as f32;
        for x in [lo, mid, f32::from_bits(mid.to_bits() - 1), f32::from_bits(mid.to_bits() + 1), f32::from_bits(lo.to_bits() + 1), f32::from_bits(hi.to_bits() - 1)] {
            table.push(x.to_bits());
            table.push((-x).to_bits());
        }
    }
    // The limits, the denormal range of the single, the infinities and NaNs.
    for bits in [0u32, 1, 0x007f_ffff, 0x0080_0000, 0x3300_0000, 0x3300_0001, 0x3380_0000, 0x3880_0000, 0x387f_ffff, 0x477f_e000, 0x477f_efff, 0x477f_f000, 0x4780_0000, 0x7f7f_ffff, 0x7f80_0000, 0x7f80_0001, 0x7fc0_0000, 0x7fff_ffff] {
        table.push(bits);
        table.push(bits | 0x8000_0000);
    }
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for _ in 0..1_000_000 {
        table.push(rng.next() ^ (rng.next() << 16));
    }
    let n = table.len() as u64;
    let bytes: Vec<u8> = table.iter().flat_map(|w| w.to_le_bytes()).collect();
    let src = a.create_buffer(&BufferDesc { label: "table", size: n * 4, usage: buffer_usage::STORAGE | buffer_usage::COPY_DST });
    let out = a.create_buffer(&BufferDesc { label: "out", size: n * 4, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC });
    a.write_buffer(src, 0, &bytes);
    let (l, pl) = layout(&a);
    let pipe = pipeline(&a, pl, format!("{F16_ROUND}\n{TABLE}"));
    let bg = a.create_bind_group(&BindGroupDesc {
        layout: l,
        entries: vec![
            BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: src, offset: 0, size: None } },
            BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: out, offset: 0, size: None } },
        ],
    });
    let groups = n.div_ceil(64) as u32;
    a.submit(CommandList {
        writes: vec![],
        commands: vec![
            Command::BeginComputePass,
            Command::SetComputePipeline(pipe),
            Command::SetBindGroup { index: 0, group: bg, dynamic_offsets: vec![] },
            Command::Dispatch { x: groups.min(65535), y: groups.div_ceil(65535), z: 1 },
            Command::EndComputePass,
        ],
    });
    let got = read(&a, out, n * 4);
    let mut bad = 0;
    for (&x, &g) in table.iter().zip(&got) {
        let want = reference(f32::from_bits(x));
        let same = if want.is_nan() { f32::from_bits(g).is_nan() } else { g == want.to_bits() };
        if !same {
            bad += 1;
            if bad <= 10 {
                eprintln!("input {x:#010x} ({}): got {g:#010x}, want {:#010x}", f32::from_bits(x), want.to_bits());
            }
        }
    }
    assert_eq!(bad, 0, "{bad} of {} inputs rounded wrongly", table.len());
}

/// The value of the half with the bits `h` (a finite one, or the infinity above the largest) as a single float.
fn reference_of_half(h: u32) -> f32 {
    let (e, m) = ((h >> 10) & 0x1f, h & 0x3ff);
    match e {
        0 => m as f32 * 2f32.powi(-24),
        31 => f32::INFINITY,
        _ => (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15),
    }
}

/// Counts the patterns `spvF16` and `spvF16Ref` (the text `reference_fn`) round differently, over all 2^32 of them.
fn count_differences(a: &DawnAdapter, reference_fn: &str) -> (u32, Vec<u32>) {
    let (l, pl) = layout(a);
    let pipe = pipeline(a, pl, format!("{F16_ROUND}\n{OLD}\n{reference_fn}\n{EXHAUSTIVE}"));
    let bad = a.create_buffer(&BufferDesc { label: "bad", size: 36, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST });
    a.write_buffer(bad, 0, &[0u8; 36]);
    // Each dispatch covers 2^26 patterns: 2^22 threads of 16.
    let started = std::time::Instant::now();
    for d in 0u32..64 {
        let p = a.create_buffer(&BufferDesc { label: "p", size: 16, usage: buffer_usage::STORAGE | buffer_usage::COPY_DST });
        a.write_buffer(p, 0, &(d << 26).to_le_bytes());
        let bg = a.create_bind_group(&BindGroupDesc {
            layout: l,
            entries: vec![
                BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: p, offset: 0, size: None } },
                BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer: bad, offset: 0, size: None } },
            ],
        });
        a.submit(CommandList {
            writes: vec![],
            commands: vec![
                Command::BeginComputePass,
                Command::SetComputePipeline(pipe),
                Command::SetBindGroup { index: 0, group: bg, dynamic_offsets: vec![] },
                Command::Dispatch { x: 32768, y: 2, z: 1 },
                Command::EndComputePass,
            ],
        });
    }
    let r = read(a, bad, 36);
    eprintln!("2^32 patterns compared in {:.1} s", started.elapsed().as_secs_f64());
    (r[0], r[1..].to_vec())
}

#[test]
#[ignore = "runs every single float through both roundings (a minute on a GPU)"]
fn matches_the_old_rounding_everywhere() {
    let Some(a) = adapter() else { return };
    // The control: a reference that is wrong for the infinities and the denormals' neighbours must be caught by the comparison.
    let broken = "fn spvF16Ref(x: f32) -> f32 { return spvF16Old(x) * 1.0000001; }";
    let (n, _) = count_differences(&a, broken);
    assert!(n > 1_000_000, "the control found only {n} differences: the comparison does not run");
    let (n, first) = count_differences(&a, "fn spvF16Ref(x: f32) -> f32 { return spvF16Old(x); }");
    for v in first.iter().take(n.min(8) as usize) {
        eprintln!("differs at {v:#010x}");
    }
    assert_eq!(n, 0, "the two roundings differ for {n} of the 2^32 patterns");
}
