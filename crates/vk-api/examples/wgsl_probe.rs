//! A probe, not part of the driver: runs the compute shader in the file named by the first argument (entry point `main`,
//! one storage buffer of `u32` at group 0 binding 0, one workgroup) on the real device behind the driver's GPU process and
//! prints the buffer's first 16 words in hex (the buffer starts filled with the byte `WGSL_PROBE_FILL`, default 0xee). It is how the float behavior of the adapter is checked against what the
//! SPIR-V translation assumes.
//!   cargo run --release -p vk-api --features dawn --example wgsl_probe -- shader.wgsl
//! (`TWILIGHT_VK_GPU_SERVER` names the GPU process executable, default `twilight-gpu` beside this executable's directory.)

use gpu::*;
use gpu_remote::{RemoteAdapter, SERVER_EXE};

fn main() {
    let path = std::env::args().nth(1).expect("usage: wgsl_probe shader.wgsl");
    let wgsl = std::fs::read_to_string(&path).expect("shader file");
    let exe = std::env::var_os("TWILIGHT_VK_GPU_SERVER").map(std::path::PathBuf::from).unwrap_or_else(|| {
        let me = std::env::current_exe().expect("current exe");
        me.parent().expect("dir").parent().expect("dir").join(SERVER_EXE)
    });
    let fill = std::env::var("WGSL_PROBE_FILL").ok().and_then(|f| u8::from_str_radix(f.trim_start_matches("0x"), 16).ok()).unwrap_or(0xee);
    let env = vec![("TWILIGHT_DAWN_TOGGLES".to_string(), Some("allow_unsafe_apis".to_string()))];
    let a = RemoteAdapter::spawn(&exe, &env).expect("GPU process");
    let cs = a.create_shader_module(&ShaderModuleDesc { label: "probe".into(), wgsl });
    let bgl = a.create_bind_group_layout(&BindGroupLayoutDesc {
        entries: vec![BindGroupLayoutEntry {
            binding: 0,
            visibility: shader_stage::COMPUTE,
            ty: BindingType::Buffer { ty: BufferBindingType::Storage, has_dynamic_offset: false, min_binding_size: 0 },
        }],
    });
    let pl = a.create_pipeline_layout(&PipelineLayoutDesc { bind_group_layouts: vec![bgl] });
    let cp = a.create_compute_pipeline(&ComputePipelineDesc {
        label: "probe".into(),
        layout: pl,
        compute: ProgrammableStage { module: cs, entry_point: "main".into() },
    });
    let out = a.create_buffer(&BufferDesc { label: "out", size: 64, usage: buffer_usage::STORAGE | buffer_usage::COPY_SRC | buffer_usage::COPY_DST });
    let bg = a.create_bind_group(&BindGroupDesc {
        layout: bgl,
        entries: vec![BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: out, offset: 0, size: None } }],
    });
    a.submit(CommandList {
        writes: vec![BufferWrite { buffer: out, offset: 0, data: vec![fill; 64] }],
        commands: vec![
            Command::BeginComputePass,
            Command::SetComputePipeline(cp),
            Command::SetBindGroup { index: 0, group: bg, dynamic_offsets: vec![] },
            Command::Dispatch { x: 1, y: 1, z: 1 },
            Command::EndComputePass,
        ],
    });
    let rb = a.readback(&ReadSource::Buffer { buffer: out, offset: 0, size: 64 });
    assert_eq!(a.wait(rb.future, 10_000_000_000), WaitResult::Completed);
    let data = a.take_readback(rb.id).expect("buffer data");
    let words: Vec<String> = data.chunks(4).map(|c| format!("{:08x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect();
    println!("adapter: {:?}", a.info());
    println!("{}", words.join(" "));
    let errors = a.take_errors();
    if !errors.is_empty() {
        println!("validation errors: {errors:?}");
    }
}
