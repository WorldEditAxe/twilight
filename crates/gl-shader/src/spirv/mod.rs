//! GL_ARB_gl_spirv: SPIR-V module parsing (`spirv`), the SPIR-V -> WGSL frontend (`frontend`) and the pure parts of
//! the GL glue of `src/spirv/gl.ts` (binary ingestion and glSpecializeShader validation; the per-shader state map and
//! the shader objects are GL-side).
pub mod frontend;
pub mod spirv;

use std::collections::HashMap;

use indexmap::IndexMap;

use crate::translator::stage_types::{ShaderStage, TranslateOptions, TranslatedStage};

pub use frontend::{compile_spirv, spirv_module_info, SpirvCompileResult, SpirvEntryPoint, SpirvModuleInfo};
pub use spirv::{is_spirv_error, parse_spirv, read_string, spirv_words, Instruction, SpirvModule};

/// SPIR-V extensions accepted by the frontend (GL_SPIR_V_EXTENSIONS).
pub const SPIRV_EXTENSIONS: [&str; 4] =
    ["SPV_KHR_storage_buffer_storage_class", "SPV_KHR_shader_draw_parameters", "SPV_KHR_post_depth_coverage", "SPV_AMD_shader_trinary_minmax"];

/// `loadSpirvBinary` validation: the module words, or the error message (GL_INVALID_VALUE).
pub fn load_spirv_binary_check(binary: &[u8], length: Option<i64>) -> Result<Vec<u32>, String> {
    let r = (|| {
        let words = spirv_words(binary, length)?;
        spirv_module_info(&words)?;
        Ok::<_, crate::error::CompileError>(words)
    })();
    r.map_err(|e| if is_spirv_error(&e) { e.message } else { format!("invalid SPIR-V binary: {}", e.message) })
}

/// `SpecializeError`: `error` is `INVALID_OPERATION` or `INVALID_VALUE`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecializeError {
    pub error: &'static str,
    pub message: String,
}

/// What `specializeSpirv` stores on the shader object.
pub struct Specialized {
    /// `shader.compileStatus`
    pub compile_status: bool,
    /// `shader.compiled`
    pub compiled: Option<TranslatedStage>,
    /// `shader.infoLog`
    pub info_log: String,
    /// `st.spec` (the specialization constants, in insertion order)
    pub spec: Vec<(u32, u32)>,
}

/// glSpecializeShader: validate, compile and report the shader's compile state. `stage` is the shader's stage
/// (`None` for tessellation shaders, which the GL layer does not support here).
pub fn specialize_spirv(
    words: &[u32], stage: Option<ShaderStage>, entry_point: &str, indices: &[u32], values: &[u32], num_spec: usize,
    opts: &TranslateOptions,
) -> Result<Specialized, SpecializeError> {
    let Some(stage) = stage else {
        return Ok(Specialized {
            compile_status: false,
            compiled: None,
            info_log: "ERROR: SPIR-V: tessellation shaders are not supported\n".to_string(),
            spec: Vec::new(),
        });
    };
    let info = spirv_module_info(words).map_err(|e| SpecializeError { error: "INVALID_OPERATION", message: e.message })?;
    let model = frontend::ir::stage_model(stage);
    if !info.entry_points.iter().any(|e| e.name == entry_point && e.model == model) {
        return Err(SpecializeError { error: "INVALID_VALUE", message: format!("no {} entry point named '{entry_point}'", stage.as_str()) });
    }
    let mut spec: IndexMap<u32, u32> = IndexMap::new();
    for i in 0..num_spec {
        let idx = indices.get(i).copied().unwrap_or(0);
        if !info.spec_ids.contains(&idx) {
            return Err(SpecializeError { error: "INVALID_VALUE", message: format!("unknown specialization constant id {idx}") });
        }
        spec.insert(idx, values.get(i).copied().unwrap_or(0));
    }
    let map: HashMap<u32, u64> = spec.iter().map(|(k, v)| (*k, u64::from(*v))).collect();
    let r = compile_spirv(words, stage, entry_point, &map, opts);
    Ok(Specialized {
        compile_status: r.ok,
        compiled: r.stage,
        info_log: if r.log.is_empty() { String::new() } else { format!("{}\n", r.log) },
        spec: spec.into_iter().collect(),
    })
}
