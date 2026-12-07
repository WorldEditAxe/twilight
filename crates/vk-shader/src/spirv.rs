//! Running `gl-shader`'s SPIR-V frontend in the Vulkan environment.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use gl_shader::spirv::compile_spirv;
use gl_shader::translator::stage_types::{MeshStage, TranslateFeatures};
use gl_shader::translator::{ShaderStage, SpirvEnv, TranslateOptions, TranslatedStage};

use crate::{Robust, ShaderError, Stage};

pub(crate) fn gl_stage(stage: Stage) -> ShaderStage {
    match stage {
        Stage::Vertex => ShaderStage::Vertex,
        Stage::Fragment => ShaderStage::Fragment,
        Stage::Compute => ShaderStage::Compute,
        Stage::TessControl => ShaderStage::TessControl,
        Stage::TessEval => ShaderStage::TessEvaluation,
        Stage::Geometry => ShaderStage::Geometry,
        // (The frontend translates task and mesh shaders as compute shaders: see `TranslateOptions::mesh`.)
        Stage::Task | Stage::Mesh => ShaderStage::Compute,
    }
}

static STORAGE_TIER1: AtomicBool = AtomicBool::new(false);
static STORAGE_TIER2: AtomicBool = AtomicBool::new(false);

/// What the device's WebGPU storage textures can do (`texture-formats-tier1` / `texture-formats-tier2`): the formats
/// and read-write accesses a shader's storage images may use natively. Set once the adapter is known.
pub fn set_storage_tiers(tier1: bool, tier2: bool) {
    STORAGE_TIER1.store(tier1, Ordering::Relaxed);
    STORAGE_TIER2.store(tier2, Ordering::Relaxed);
}

/// Whether the device has WGSL's subgroups: without them the subgroups are emulated, four invocations each, and the shaders'
/// operations have no WGSL subgroup builtin in them (`gl_shader::subgroup_emu`). Set once the adapter is known.
pub fn set_subgroups(available: bool) {
    gl_shader::subgroup::set_single_invocation_subgroups(false);
    gl_shader::subgroup_emu::set_emulated_subgroups(!available);
}

static UNIFORMITY_OPT_OUT: AtomicBool = AtomicBool::new(true);

/// Whether a module may skip WGSL's uniformity analysis (`enable chromium_disable_uniformity_analysis`): Dawn takes the extension
/// only on a device with its `allow_unsafe_apis` toggle, which the desktop driver's GPU process has and a browser's WebGPU does not
/// (it rejects the module, and the pipeline made of it does nothing). Without it, the subgroup operations of divergent control flow
/// are let through by turning their diagnostic off, and barriers must sit where the analysis sees uniform control flow (the mesh and
/// task passes put theirs in the entry point, outside the shader's function). Set by the platform before instances are made.
pub fn set_uniformity_opt_out(allowed: bool) {
    UNIFORMITY_OPT_OUT.store(allowed, Ordering::Relaxed);
}

/// What `set_uniformity_opt_out` was last given.
pub(crate) fn uniformity_opt_out() -> bool {
    UNIFORMITY_OPT_OUT.load(Ordering::Relaxed)
}

/// What `set_storage_tiers` was last given.
pub(crate) fn storage_tiers() -> (bool, bool) {
    (STORAGE_TIER1.load(Ordering::Relaxed), STORAGE_TIER2.load(Ordering::Relaxed))
}

/// The frontend's translation of `entry_point`: WGSL for the body, the stage's interface, and the descriptors it uses.
pub(crate) fn translate(words: &[u32], entry_point: &str, stage: Stage, spec: &HashMap<u32, Vec<u8>>, robust: Robust) -> Result<TranslatedStage, ShaderError> {
    let (storage_tier1, storage_tier2) = storage_tiers();
    let features = TranslateFeatures {
        storage_tier1,
        storage_tier2,
        robust_buffers: robust.buffers,
        wide_indexing: robust.window_words != 0,
        uniform_storage: robust.uniform_storage,
        buffered_images: robust.buffered_images,
        pool_textures_from: robust.pool_textures_from,
        storage_table: robust.storage_table,
        shared_in_buffer: robust.shared_in_buffer,
        pool_excluded: robust.pool_excluded,
        sampler_less_ints: robust.sampler_less_ints,
        robust_images: robust.images,
        filter_minmax: robust.filter_minmax,
        filter_cubic: robust.filter_cubic,
        fragment_rate: robust.fragment_rate && stage == Stage::Fragment,
        ms_once: robust.ms_once && stage == Stage::Fragment,
        const_pool: robust.const_pool,
        heap_lengths: robust.heap_lengths,
        ..Default::default()
    };
    // A scalar constant is up to eight bytes of its word(s); the data of an array constant is all of them.
    let scalars: HashMap<u32, u64> = spec
        .iter()
        .map(|(id, bytes)| {
            let mut word = [0u8; 8];
            let n = bytes.len().min(8);
            word[..n].copy_from_slice(&bytes[..n]);
            (*id, u64::from_le_bytes(word))
        })
        .collect();
    // (Only an `OpSpecConstantDataKHR` reads them, whatever their length.)
    let spec_data = spec.iter().map(|(id, bytes)| (*id, bytes.clone())).collect();
    let mesh = match stage {
        Stage::Task => Some(MeshStage::Task),
        Stage::Mesh => Some(MeshStage::Mesh),
        _ => None,
    };
    let opts = TranslateOptions { spirv_env: SpirvEnv::Vulkan, features, spec_data, mesh, ..Default::default() };
    let r = compile_spirv(words, gl_stage(stage), entry_point, &scalars, &opts);
    match r.stage {
        Some(st) if r.ok => {
            if st.descriptors.is_none() {
                return Err(ShaderError::new("the SPIR-V frontend returned no descriptor table"));
            }
            Ok(st)
        }
        _ => Err(ShaderError::new(r.log)),
    }
}
