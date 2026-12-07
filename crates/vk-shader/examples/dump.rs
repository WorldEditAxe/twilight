//! Developer tool: what the GL SPIR-V frontend makes of a module. `cargo run -p vk-shader --example dump -- file.spv vertex|fragment|compute [entry]`
use gl_shader::spirv::compile_spirv;
use gl_shader::translator::{ShaderStage, SpirvEnv, TranslateOptions};

#[path = "../tests/common/mod.rs"]
mod common;

/// `WGSL=1`: the module `vk_shader::generate` makes, with the descriptors placed the way the engine places them.
fn wgsl(words: &[u32], entry: &str, stage: vk_shader::Stage) {
    let info = vk_shader::analyze(words, entry, stage).unwrap();
    println!("{info:#?}");
    let mut map = common::binding_map(&info);
    // `FSR=1`: a device with fragment shading rates, the primitive's rate at location 3 and the attachment at binding 7.
    if std::env::var_os("FSR").is_some() {
        map.robust.fragment_rate = true;
        map.fsr = Some(vk_shader::FragmentRate { primitive_varying: Some(3), attachment: Some((0, 7)), density: std::env::var_os("DENSITY").map(|_| (0, 8)) });
    }
    match vk_shader::generate(words, entry, stage, &Default::default(), &map) {
        Ok(m) => println!("--- wgsl\n{}", m.wgsl),
        Err(e) => println!("generate failed: {e}"),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut words = common::read_words(std::path::Path::new(&a[1]));
    // `COUNT=n`: every unbounded descriptor array is n long, as a layout would say.
    if let Some(n) = std::env::var("COUNT").ok().and_then(|n| n.parse::<u32>().ok()) {
        if let Some(sized) = vk_shader::size_runtime_descriptor_arrays(&words, &|_, _| Some(n)) {
            words = sized;
        }
    }
    // `MESH=1 dump mesh.spv mesh task.spv`: every pass of a mesh draw (the fixtures' names, without `.spv`).
    if std::env::var_os("MESH").is_some() {
        let name = |p: &str| std::path::Path::new(p).file_name().unwrap().to_string_lossy().trim_end_matches(".spv").to_string();
        for (what, pass) in common::mesh_passes(&name(&a[1]), a.get(3).map(|t| name(t)).as_deref()) {
            println!("--- {what}\n{}", pass.wgsl);
        }
        return;
    }
    if std::env::var_os("WGSL").is_some() {
        let stage = match a[2].as_str() {
            "vertex" => vk_shader::Stage::Vertex,
            "fragment" => vk_shader::Stage::Fragment,
            _ => vk_shader::Stage::Compute,
        };
        return wgsl(&words, a.get(3).map(String::as_str).unwrap_or("main"), stage);
    }
    let stage = ShaderStage::parse(&a[2]).unwrap();
    let entry = a.get(3).map(String::as_str).unwrap_or("main");
    let env = if std::env::var_os("GL_ENV").is_some() { SpirvEnv::OpenGl } else { SpirvEnv::Vulkan };
    let r = compile_spirv(&words, stage, entry, &Default::default(), &TranslateOptions { spirv_env: env, ..Default::default() });
    println!("ok={} log={}", r.ok, r.log);
    let Some(st) = r.stage else { return };
    println!("--- body\n{}", st.body);
    println!("--- main_fn={} main_args={:?}", st.main_fn, st.main_args);
    for i in &st.inputs {
        let i = i.borrow();
        println!("input {} loc={:?} acc={} ty={:?} interp={:?}", i.name, i.location, i.accessor, i.ty, i.interpolation);
    }
    for i in &st.outputs {
        let i = i.borrow();
        println!("output {} loc={:?} idx={:?} acc={} ty={:?}", i.name, i.location, i.index, i.accessor, i.ty);
    }
    println!("builtin_in={:?} builtin_out={:?} enables={:?}", st.builtin_inputs, st.builtin_outputs, st.enables);
    for b in &st.blocks {
        println!("block {:?}", b.borrow());
    }
    for s in &st.samplers {
        println!("sampler {:?}", s);
    }
    for s in &st.images {
        println!("image {:?}", s.borrow());
    }
    for s in &st.default_uniforms {
        println!("default uniform {:?}", s.borrow());
    }
    if let Some(d) = &st.descriptors {
        for e in &d.entries {
            println!("descriptor {e:?}");
        }
        println!("push {:?}", d.push_constants);
    }
    println!("uses_default_block={} workgroup_size={:?}", st.uses_default_block, st.workgroup_size);
}
