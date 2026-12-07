//! SPIR-V frontend: public entry points (module info, compileSpirv). Ports `src/spirv/frontend/entry.ts`.
use std::collections::HashMap;

use indexmap::IndexSet;

use crate::error::CompileError;
use crate::spirv::spirv::{is_spirv_error, parse_spirv, read_string, Decoration, Op};
use crate::translator::stage_types::{ShaderStage, TranslateOptions, TranslatedStage};

use super::base::SpirvFrontend;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvEntryPoint {
    pub name: String,
    pub model: u32,
}

#[derive(Clone, Debug)]
pub struct SpirvModuleInfo {
    pub entry_points: Vec<SpirvEntryPoint>,
    pub spec_ids: IndexSet<u32>,
}

pub struct SpirvCompileResult {
    pub ok: bool,
    pub log: String,
    pub stage: Option<TranslatedStage>,
}

/// Entry points and specialization constant ids of a module (for glSpecializeShader validation).
pub fn spirv_module_info(words: &[u32]) -> Result<SpirvModuleInfo, CompileError> {
    let module = parse_spirv(words)?;
    let mut entry_points = Vec::new();
    let mut spec_ids = IndexSet::new();
    for ins in &module.instructions {
        if ins.op == Op::EntryPoint {
            entry_points.push(SpirvEntryPoint { model: ins.w[0], name: read_string(&ins.w, 2).0 });
        } else if ins.op == Op::Decorate && ins.w[1] == Decoration::SpecId {
            spec_ids.insert(ins.w[2]);
        }
    }
    Ok(SpirvModuleInfo { entry_points, spec_ids })
}

/// Compile a SPIR-V module entry point to a translated stage. `spec` maps SpecId -> 32-bit value.
pub fn compile_spirv(words: &[u32], stage: ShaderStage, entry_point: &str, spec: &HashMap<u32, u64>, opts: &TranslateOptions) -> SpirvCompileResult {
    let run = || -> Result<TranslatedStage, CompileError> {
        let mut module = parse_spirv(words)?;
        super::long_vectors::lower(&mut module, spec)?;
        let fe = SpirvFrontend::new(module, stage, spec.clone(), opts.clone());
        fe.compile(entry_point)
    };
    match run() {
        Ok(st) => SpirvCompileResult { ok: true, log: st.warnings.join("\n"), stage: Some(st) },
        Err(err) => {
            let msg = if is_spirv_error(&err) { err.message.clone() } else { format!("internal compiler error: {}", err.message) };
            SpirvCompileResult { ok: false, log: format!("ERROR: SPIR-V: {msg}"), stage: None }
        }
    }
}
