//! Program linking: glLinkProgram, transform feedback varyings, glUseProgram.
//!
//! Ports `src/gl/programs/link.ts` (the transform feedback layout helpers are in `link_xfb.rs`). Linking runs inside
//! the share lock because the gl-shader stages and layouts are `Rc` graphs; everything the link needs from the
//! context (glGet limits, GLSL settings) is gathered first into [`LinkEnv`], so that nothing queries the context
//! (and thereby possibly the share group) while the lock is held.

use std::rc::Rc;

use gl_shader::linker::{link_program, LinkOptions, MaxAtomicCounters, MaxBlockSize, ProgramLayout, StageLimitsCombined, StageLimits, StageMap};
use gl_shader::translator::stage_types::{Geometry4Options, GsInput, GsOutput, IncludeResolver, TranslateOptions};
use gl_shader::translator::{compile_glsl, compile_glsl_units, ShaderStage, TranslatedStage};
use gl_shader::types::{component_count, GType};
use indexmap::IndexMap;

use super::include::{include_resolver, IncludeEnv};
use super::limits::BlockKind;
use super::link_xfb::{compute_xfb, spirv_xfb, xfb_from_shader};
use super::shaders::GlslSettings;
use super::{Gs4Params, Locked, ProgramBinarySnapshot, ShaderOrProgram, SnapshotShader, XfbLayout};
use crate::enums::*;
use crate::share::ShareTables;
use crate::{Context, GlError, GlResult, Profile};

/// ARB_geometry_shader4 program parameters.
pub const GS4_VERTICES_OUT: u32 = 0x8dda;
pub const GS4_INPUT_TYPE: u32 = 0x8ddb;
pub const GS4_OUTPUT_TYPE: u32 = 0x8ddc;

/// GL 4.6 §7.10: samplers of different types (texture targets) must not use the same texture unit (an
/// INVALID_OPERATION at draw time, a failed glValidateProgram); see [`super::pipelines::sampler_unit_conflict`].
/// TS `samplerConflict`.
pub(crate) fn sampler_conflict(t: &ShareTables, programs: &[u32]) -> Option<String> {
    super::pipelines::sampler_unit_conflict(t, programs)
}

/// Everything linking reads from the context, as plain data.
pub(crate) struct LinkEnv {
    pub settings: GlslSettings,
    pub compat: bool,
    pub native_es: bool,
    pub default_es: bool,
    pub max_vertex_attribs: i64,
    pub max_uniform_locations: i64,
    pub max_uniform_components: StageLimits,
    pub max_image_uniforms: StageLimitsCombined,
    pub max_storage_textures: i64,
    pub storage_caps: gl_shader::image_codec::StorageCaps,
    pub max_output_resources: i64,
    pub max_texture_units: StageLimitsCombined,
    pub max_combined_atomic_counters: MaxAtomicCounters,
    pub max_uniform_blocks: StageLimitsCombined,
    pub max_storage_blocks: StageLimitsCombined,
    pub max_block_size: MaxBlockSize,
    pub max_xfb_separate_components: i64,
    /// `GL_MAX_*_SHADER_STORAGE_BLOCKS` by stage, and `GL_MAX_COMBINED_SHADER_STORAGE_BLOCKS`.
    pub ssbo_stage_limits: Vec<(ShaderStage, i64, &'static str)>,
    pub ssbo_combined_limit: i64,
}

/// A shader as the link sees it (plain copy of what it needs from the table, plus the shared translation).
struct ShaderInfo {
    compiled: Option<Rc<TranslatedStage>>,
    compile_status: bool,
    /// `compiledSource`.
    source: String,
    include: Option<IncludeEnv>,
    spirv: Option<super::SpirvState>,
}

fn gs4_input(t: u32) -> GsInput {
    match t {
        GL_POINTS => GsInput::Points,
        GL_LINES => GsInput::Lines,
        GL_LINES_ADJACENCY => GsInput::LinesAdjacency,
        GL_TRIANGLES => GsInput::Triangles,
        GL_TRIANGLES_ADJACENCY => GsInput::TrianglesAdjacency,
        _ => GsInput::Triangles,
    }
}

fn gs4_output(t: u32) -> GsOutput {
    match t {
        GL_POINTS => GsOutput::Points,
        GL_LINE_STRIP => GsOutput::LineStrip,
        GL_TRIANGLE_STRIP => GsOutput::TriangleStrip,
        _ => GsOutput::TriangleStrip,
    }
}

/// GLSL options of one stage of a program: the ARB_geometry_shader4 program parameters for its geometry shader (TS
/// `stageGlslOptions`).
fn stage_glsl_options(env: &LinkEnv, gs4: &Gs4Params, stage: ShaderStage, include: Option<IncludeResolver>) -> TranslateOptions {
    let mut o = env.settings.options(include);
    if stage == ShaderStage::Geometry && env.compat {
        o.geometry4 = Some(Geometry4Options { input: gs4_input(gs4.input_type), output: gs4_output(gs4.output_type), max_vertices: gs4.vertices_out });
    }
    o
}

fn resolver(i: &Option<IncludeEnv>) -> Option<IncludeResolver> {
    i.as_ref().map(|e| include_resolver(e.clone()))
}

/// Retranslate stages with images forced buffer-backed (see glLinkProgram); false when a stage cannot be (TS
/// `retranslateBuffered`).
fn retranslate_buffered(
    env: &LinkEnv, gs4: &Gs4Params, stages: &mut StageMap, per_stage: &IndexMap<ShaderStage, Vec<usize>>, infos: &[ShaderInfo],
    forced: &mut IndexMap<ShaderStage, Vec<String>>, need: &IndexMap<ShaderStage, Vec<String>>,
) -> bool {
    for (stage, names) in need {
        let list: Vec<&ShaderInfo> = per_stage.get(stage).map(|v| v.iter().map(|i| &infos[*i]).collect()).unwrap_or_default();
        let prev = forced.get(stage).cloned().unwrap_or_default();
        let mut all = prev.clone();
        for n in names {
            if !all.contains(n) {
                all.push(n.clone());
            }
        }
        if list.is_empty() || list.iter().any(|s| s.spirv.is_some()) || all.len() == prev.len() {
            return false;
        }
        forced.insert(*stage, all.clone());
        let mut opts = stage_glsl_options(env, gs4, *stage, resolver(&list[0].include));
        opts.force_buffered_images = all;
        let r = if list.len() > 1 {
            let srcs: Vec<String> = list.iter().map(|s| s.source.clone()).collect();
            compile_glsl_units(&srcs, *stage, &opts)
        } else {
            compile_glsl(&list[0].source, *stage, &opts)
        };
        match r.stage {
            Some(st) if r.ok => {
                stages.insert(*stage, Rc::new(st));
            }
            _ => return false,
        }
    }
    true
}

/// The stage a shader type enum translates as (TS `STAGE` of `upgradeMixedImages`).
fn stage_of_type(ty: u32) -> Option<ShaderStage> {
    Some(match ty {
        GL_VERTEX_SHADER => ShaderStage::Vertex,
        GL_FRAGMENT_SHADER => ShaderStage::Fragment,
        GL_GEOMETRY_SHADER => ShaderStage::Geometry,
        GL_TESS_CONTROL_SHADER => ShaderStage::TessControl,
        GL_TESS_EVALUATION_SHADER => ShaderStage::TessEvaluation,
        GL_COMPUTE_SHADER => ShaderStage::Compute,
        _ => return None,
    })
}

/// The relink of `upgradeMixedImages`: retranslates the program's stages from the sources it was linked with, with
/// the images `need` (image name per stage) forced buffer-backed, and links again. The program keeps its uniform
/// values, units and bindings; `false`: nothing was changed (the program keeps its storage-texture images).
pub(super) fn relink_buffered(t: &mut ShareTables, name: u32, env: &LinkEnv, need: &IndexMap<ShaderStage, Vec<String>>) -> bool {
    let Some(p) = t.program_opt(name) else { return false };
    let (Some(old_layout), Some(snap)) = (p.layout.as_ref(), p.binary_snapshot.as_ref()) else { return false };
    let old_layout: Rc<ProgramLayout> = Rc::clone(&**old_layout);
    // Retranslate from the sources the program was linked with.
    let mut sources: IndexMap<ShaderStage, Vec<String>> = IndexMap::new();
    for s in &snap.shaders {
        if s.spirv.is_some() {
            return false;
        }
        let Some(st) = stage_of_type(s.ty) else { return false };
        sources.entry(st).or_default().push(s.source.clone());
    }
    let mut forced: IndexMap<ShaderStage, Vec<String>> = p.forced_buffered.clone().unwrap_or_default();
    for (st, names) in need {
        let e = forced.entry(*st).or_default();
        for n in names {
            if !e.contains(n) {
                e.push(n.clone());
            }
        }
    }
    let gs4 = p.gs4;
    let mut stages: StageMap = (*p.linked_stages).clone();
    let (attrib, frag, separable, no_vertex) = (p.attrib_bindings.clone(), p.frag_data_bindings.clone(), p.separable, p.no_vertex_stage);
    let translate = |stages: &mut StageMap, forced: &IndexMap<ShaderStage, Vec<String>>, st: ShaderStage| -> bool {
        let Some(list) = sources.get(&st).filter(|l| !l.is_empty()) else { return false };
        let mut opts = stage_glsl_options(env, &gs4, st, None);
        opts.force_buffered_images = forced.get(&st).cloned().unwrap_or_default();
        let r = if list.len() > 1 { compile_glsl_units(list, st, &opts) } else { compile_glsl(&list[0], st, &opts) };
        match r.stage {
            Some(s) if r.ok => {
                stages.insert(st, Rc::new(s));
                true
            }
            _ => false,
        }
    };
    let keys: Vec<ShaderStage> = forced.keys().copied().collect();
    for st in keys {
        if !translate(&mut stages, &forced, st) {
            return false;
        }
    }
    let mut layout: Option<ProgramLayout> = None;
    for _ in 0..6 {
        if layout.is_some() {
            break;
        }
        let opts = LinkOptions {
            attrib_locations: Some(attrib.clone()),
            frag_data_locations: Some(frag.clone()),
            max_vertex_attribs: Some(env.max_vertex_attribs),
            max_uniform_locations: Some(env.max_uniform_locations),
            storage_caps: Some(env.storage_caps),
            separable: separable || no_vertex,
            per_vertex_redeclaration: separable,
            allow_empty: env.compat,
            ..LinkOptions::default()
        };
        match link_program(&stages, &opts) {
            Ok(l) => layout = Some(l),
            Err(e) => {
                let Some(m) = e.buffered_image_mismatch else { return false };
                for (st, names) in m {
                    let f = forced.entry(st).or_default();
                    for n in names {
                        if !f.contains(&n) {
                            f.push(n);
                        }
                    }
                    if !translate(&mut stages, &forced, st) {
                        return false;
                    }
                }
            }
        }
    }
    let Some(mut layout) = layout else { return false };
    // The uniforms must stay where they are (values, locations); opaque units and block bindings carry over.
    let same = old_layout
        .uniforms
        .iter()
        .all(|u| u.block_index >= 0 || layout.uniforms.iter().any(|x| x.name == u.name && x.offset == u.offset && x.location == u.location));
    if !same || layout.default_block_size < old_layout.default_block_size {
        return false;
    }
    for s in layout.samplers.iter_mut() {
        if let Some(o) = old_layout.samplers.iter().find(|x| x.gl_name == s.gl_name) {
            s.unit = o.unit;
        }
    }
    for im in layout.images.iter_mut() {
        if let Some(o) = old_layout.images.iter().find(|x| x.gl_name == im.gl_name) {
            im.unit = o.unit;
        }
    }
    let Ok(p) = t.program_mut(name, "glLinkProgram") else { return false };
    let mut data = vec![0u8; layout.default_block_size.max(0) as usize];
    for init in &layout.default_init {
        let off = init.offset.max(0) as usize;
        if off < data.len() {
            let n = init.data.len().min(data.len() - off);
            data[off..off + n].copy_from_slice(&init.data[..n]);
        }
    }
    let n = p.uniform_data.len().min(data.len());
    data[..n].copy_from_slice(&p.uniform_data[..n]);
    p.uniform_data = data;
    p.sampler_records = None;
    p.uniform_version += 1;
    p.layout = Some(Locked::new(Rc::new(layout)));
    p.linked_stages = Locked::new(stages);
    p.forced_buffered = Some(forced);
    p.modules.clear();
    p.link_generation += 1;
    true
}

/// GL 4.6 section 7.8: shader storage blocks active in a stage, and in all stages, are limited (piglit
/// arb_shader_storage_buffer_object maxblocks). The message, or `None` (TS `storageBlockLimitError`).
fn storage_block_limit_error(env: &LinkEnv, l: &ProgramLayout) -> Option<String> {
    // (GL 4.6 section 7.3: the images and storage blocks of all the stages, each stage's counted, and the outputs of the fragment stage.)
    let mut stages: Vec<ShaderStage> = Vec::new();
    let mut per_stage = 0usize;
    for vars in l.images.iter().map(|i| i.vars.iter().map(|v| v.stage).collect::<Vec<_>>()).chain(l.storage_blocks.iter().map(|b| b.vars.iter().map(|v| v.stage).collect::<Vec<_>>())) {
        stages.clear();
        for s in vars {
            if !stages.contains(&s) {
                stages.push(s);
            }
        }
        per_stage += stages.len();
    }
    let resources = (per_stage + l.frag_outputs.len()) as i64;
    if resources > env.max_output_resources {
        return Some(format!("the program uses {resources} images, shader storage blocks and outputs (GL_MAX_COMBINED_SHADER_OUTPUT_RESOURCES is {})", env.max_output_resources));
    }
    let mut counts: IndexMap<ShaderStage, i64> = IndexMap::new();
    let mut total = 0i64;
    for b in &l.storage_blocks {
        let mut seen: Vec<ShaderStage> = Vec::new();
        for v in &b.vars {
            if !seen.contains(&v.stage) {
                seen.push(v.stage);
            }
        }
        for st in seen {
            *counts.entry(st).or_insert(0) += 1;
            total += 1;
        }
    }
    for (st, n) in &counts {
        let (_, max, pname) = env.ssbo_stage_limits.iter().find(|(s, _, _)| s == st).copied().unwrap_or((*st, 0, ""));
        if *n > max {
            return Some(format!("the {} shader uses {n} shader storage blocks ({pname} is {max})", st.as_str()));
        }
    }
    if total > env.ssbo_combined_limit {
        return Some(format!(
            "the program uses {total} shader storage blocks (GL_MAX_COMBINED_SHADER_STORAGE_BLOCKS is {})",
            env.ssbo_combined_limit
        ));
    }
    None
}

/// The product of the vertex count and the output varying components (MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS).
fn total_components(t: &GType) -> i64 {
    match t {
        GType::Array(of, n) => (*n).max(1) * total_components(of),
        GType::Struct(s) => s.fields.iter().map(|f| total_components(&f.ty)).sum(),
        t => i64::from(component_count(t)),
    }
}

/// What a link leaves on the program besides success (the TS assigns these while it goes, so a failing link keeps
/// the ones it got to).
#[derive(Default)]
struct Partial {
    no_vertex_stage: Option<bool>,
    from_spirv: Option<bool>,
    clear_xfb: bool,
}

struct Linked {
    stages: StageMap,
    layout: ProgramLayout,
    xfb: Option<XfbLayout>,
}

/// The program fields the link reads, copied out of the table.
struct ProgramInput {
    shaders: Vec<u32>,
    attrib_bindings: IndexMap<String, i64>,
    frag_data_bindings: IndexMap<String, (i64, i64)>,
    separable: bool,
    gs4: Gs4Params,
    tf_varyings: Vec<String>,
    tf_mode: u32,
}

fn link_stages(t: &ShareTables, p: &ProgramInput, env: &LinkEnv, part: &mut Partial) -> Result<Linked, String> {
    let mut infos: Vec<ShaderInfo> = Vec::new();
    let mut stages: StageMap = StageMap::default();
    let mut per_stage: IndexMap<ShaderStage, Vec<usize>> = IndexMap::new();
    for sn in &p.shaders {
        let Some(ShaderOrProgram::Shader(s)) = t.shaders_and_programs.get(*sn) else { continue };
        let compiled = s.compiled.as_ref().map(|c| Rc::clone(&**c));
        if !s.compile_status || compiled.is_none() {
            return Err(format!("error: attached {} shader is not compiled\n", s.stage.as_str()));
        }
        per_stage.entry(s.stage).or_default().push(infos.len());
        stages.insert(s.stage, compiled.clone().expect("checked"));
        infos.push(ShaderInfo {
            compiled,
            compile_status: s.compile_status,
            source: s.compiled_source.clone(),
            include: s.include.clone(),
            spirv: s.spirv.clone(),
        });
    }
    debug_assert!(infos.iter().all(|i| i.compile_status && i.compiled.is_some()));
    // GL 4.6 section 7.3: all the attached shaders must have the same SPIR_V_BINARY state.
    if infos.iter().any(|i| i.spirv.is_some()) && infos.iter().any(|i| i.spirv.is_none()) {
        return Err("error: SPIR-V and GLSL shaders cannot be linked together (SPIR_V_BINARY differs)\n".to_string());
    }
    let gs4 = &p.gs4;
    for (stage, list) in &per_stage {
        if list.len() < 2 {
            continue;
        }
        // Several shader objects of a stage: translate their sources together (shared globals, functions defined in
        // one and called from another).
        if list.iter().any(|i| infos[*i].spirv.is_some()) {
            return Err(format!("error: SPIR-V and multiple {} shader objects cannot be linked together\n", stage.as_str()));
        }
        let srcs: Vec<String> = list.iter().map(|i| infos[*i].source.clone()).collect();
        let opts = stage_glsl_options(env, gs4, *stage, resolver(&infos[list[0]].include));
        let r = compile_glsl_units(&srcs, *stage, &opts);
        match r.stage {
            Some(st) if r.ok => {
                stages.insert(*stage, Rc::new(st));
            }
            _ => return Err(format!("error: {} shaders: {}\n", stage.as_str(), strip_error_prefix(&r.log))),
        }
    }
    // ARB_geometry_shader4: the geometry shader takes its primitives and vertex count from the program parameters.
    if let Some(gs_list) = per_stage.get(&ShaderStage::Geometry) {
        if stages.get(&ShaderStage::Geometry).is_some_and(|g| g.geometry4) {
            if gs4.vertices_out <= 0 {
                return Err("error: GEOMETRY_VERTICES_OUT_ARB is 0 (ARB_geometry_shader4)\n".to_string());
            }
            if gs_list.len() == 1 {
                let r = compile_glsl(&infos[gs_list[0]].source, ShaderStage::Geometry, &stage_glsl_options(env, gs4, ShaderStage::Geometry, None));
                match r.stage {
                    Some(st) if r.ok => {
                        stages.insert(ShaderStage::Geometry, Rc::new(st));
                    }
                    _ => return Err(format!("error: geometry shader: {}\n", strip_error_prefix(&r.log))),
                }
            }
            let g = &stages[&ShaderStage::Geometry];
            let comps: i64 = g.outputs.iter().filter(|o| !o.borrow().name.starts_with("gl_")).map(|o| total_components(&o.borrow().ty)).sum();
            if comps * gs4.vertices_out > crate::limits::MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS {
                return Err(format!(
                    "error: GEOMETRY_VERTICES_OUT_ARB ({}) times the {comps} output components exceeds GL_MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS\n",
                    gs4.vertices_out
                ));
            }
        }
    }
    let has = |s: ShaderStage| stages.contains_key(&s);
    // GL 4.6 section 7.3: a program without a vertex shader links (vertex processing is then undefined: draws with it
    // render nothing); its interfaces are checked like a separable program's.
    if env.default_es && !p.separable && !has(ShaderStage::Compute) && !has(ShaderStage::Vertex) {
        return Err("error: no vertex shader attached\n".to_string()); // OpenGL ES: a program needs both stages
    }
    // Compatibility profile: a program without a vertex shader uses fixed-function vertex processing; it needs a
    // fragment shader (or no shader at all).
    if env.compat && !p.separable && !has(ShaderStage::Compute) && !has(ShaderStage::Vertex) && !(has(ShaderStage::Fragment) || stages.is_empty()) {
        return Err("error: no vertex shader attached (WebGPU requires a vertex stage)\n".to_string());
    }
    // GL 4.6 section 7.3: a non-separable program with tessellation or geometry shaders needs a vertex shader.
    // EXT_separate_shader_objects (compatibility): not an ARB_geometry_shader4 geometry shader (GLSL < 1.50, built-in
    // input varyings), which the vertex stage of another program or fixed-function processing feeds.
    let gs4_alone = env.compat
        && stages.get(&ShaderStage::Geometry).is_some_and(|g| g.geometry4 && g.inputs.iter().all(|i| i.borrow().name.starts_with("gl_")))
        && !has(ShaderStage::TessControl)
        && !has(ShaderStage::TessEvaluation);
    if !p.separable && !has(ShaderStage::Vertex) && !gs4_alone && (has(ShaderStage::Geometry) || has(ShaderStage::TessControl) || has(ShaderStage::TessEvaluation)) {
        return Err("error: a program with tessellation or geometry shaders needs a vertex shader\n".to_string());
    }
    let no_vertex_stage = !env.compat && !has(ShaderStage::Compute) && !has(ShaderStage::Vertex) && !stages.is_empty();
    part.no_vertex_stage = Some(no_vertex_stage);
    let from_spirv = infos.iter().any(|i| i.spirv.is_some());
    part.from_spirv = Some(from_spirv);
    let mut forced: IndexMap<ShaderStage, Vec<String>> = IndexMap::new();
    let layout = loop {
        let opts = LinkOptions {
            attrib_locations: Some(p.attrib_bindings.clone()),
            frag_data_locations: Some(p.frag_data_bindings.clone()),
            max_vertex_attribs: Some(env.max_vertex_attribs),
            max_uniform_locations: Some(env.max_uniform_locations),
            max_uniform_components: Some(env.max_uniform_components.clone()),
            max_image_uniforms: Some(env.max_image_uniforms.clone()),
            // (A SPIR-V module is not translated again here: `retranslate_buffered`.)
            max_storage_textures: (!from_spirv).then_some(env.max_storage_textures),
            storage_caps: (!from_spirv).then_some(env.storage_caps),
            max_texture_units: if env.native_es { Some(env.max_texture_units.clone()) } else { None },
            max_combined_atomic_counters: Some(env.max_combined_atomic_counters),
            max_uniform_blocks: Some(env.max_uniform_blocks.clone()),
            max_storage_blocks: Some(env.max_storage_blocks.clone()),
            max_block_size: Some(env.max_block_size),
            separable: p.separable || no_vertex_stage || gs4_alone,
            per_vertex_redeclaration: p.separable,
            allow_empty: env.compat,
        };
        match link_program(&stages, &opts) {
            Ok(l) => break l,
            Err(e) => {
                // An image buffer-backed in one stage (atomics, a format or access storage textures lack, coherent
                // accesses) is backed by its buffer in every stage: retranslate the others with it forced.
                if let Some(need) = &e.buffered_image_mismatch {
                    if retranslate_buffered(env, gs4, &mut stages, &per_stage, &infos, &mut forced, need) {
                        continue;
                    }
                }
                return Err(format!("error: {}\n", e.message));
            }
        }
    };
    // GL 4.6 section 7.8: shader storage blocks active in a stage, and in all stages, are limited.
    if let Some(m) = storage_block_limit_error(env, &layout) {
        return Err(format!("error: {m}\n"));
    }
    // Transform feedback layout.
    part.clear_xfb = true;
    let xfb_src = stages.get(&ShaderStage::Geometry).or_else(|| stages.get(&ShaderStage::TessEvaluation)).or_else(|| stages.get(&ShaderStage::Vertex)).cloned();
    let mut xfb: Option<XfbLayout> = None;
    if from_spirv {
        // ARB_gl_spirv: captured outputs come from the Xfb decorations (glTransformFeedbackVaryings is ignored).
        if let Some(d) = xfb_src.as_ref().and_then(|s| s.xfb_decl.as_ref()) {
            xfb = Some(spirv_xfb(d));
        }
    } else if let Some(x) = xfb_src.as_ref().and_then(|s| s.xfb.as_ref()) {
        // Captures declared in the shader (xfb_offset) replace glTransformFeedbackVaryings (GL 4.6 section 11.1.2.1).
        xfb = Some(xfb_from_shader(x));
    } else if !p.tf_varyings.is_empty() {
        // A separable program without a vertex processing stage that can be captured (e.g. only a TCS) ignores the
        // varyings (KHR-GL46.tessellation_shader.single.xfb_captures_data_from_correct_stage).
        // (OpenGL ES fails the link instead: KHR-GLES32 tessellation_shader.single.xfb_captures_data_from_correct_stage.)
        match &xfb_src {
            None if !p.separable || env.native_es => return Err("error: transform feedback requires a vertex shader\n".to_string()),
            None => {}
            Some(src) => match compute_xfb(src, &p.tf_varyings, p.tf_mode == GL_SEPARATE_ATTRIBS, env.max_xfb_separate_components) {
                Ok(x) => xfb = Some(x),
                Err(e) => return Err(format!("error: {e}\n")),
            },
        }
    }
    Ok(Linked { stages, layout, xfb })
}

/// Strips the `ERROR: ` prefixes of a log (`log.replace(/^ERROR: /gm, '')`).
fn strip_error_prefix(log: &str) -> String {
    log.split('\n').map(|l| l.strip_prefix("ERROR: ").unwrap_or(l)).collect::<Vec<_>>().join("\n")
}

/// TS `linkProgramBody` on the locked tables.
fn link_program_body(t: &mut ShareTables, name: u32, env: &LinkEnv, in_active_xfb: bool) -> GlResult<()> {
    if in_active_xfb {
        return Err(GlError::invalid_operation("glLinkProgram: program is used by an active transform feedback"));
    }
    let input = {
        let p = t.program_mut(name, "glLinkProgram")?;
        p.link_status = false;
        p.info_log.clear();
        p.separable_linked = p.separable;
        ProgramInput {
            shaders: p.shaders.clone(),
            attrib_bindings: p.attrib_bindings.clone(),
            frag_data_bindings: p.frag_data_bindings.clone(),
            separable: p.separable,
            gs4: p.gs4,
            tf_varyings: p.tf_varyings.clone(),
            tf_mode: p.tf_mode,
        }
    };
    let mut part = Partial::default();
    let result = link_stages(t, &input, env, &mut part);
    // The snapshot of the shaders (SPIR-V modules or sources) is taken from the table before the program is borrowed.
    let snapshot_shaders: Vec<SnapshotShader> = match &result {
        Ok(_) => input
            .shaders
            .iter()
            .filter_map(|sn| match t.shaders_and_programs.get(*sn) {
                Some(ShaderOrProgram::Shader(s)) => Some(match &s.spirv {
                    Some(sp) => SnapshotShader {
                        ty: s.ty,
                        source: String::new(),
                        spirv: Some((sp.words.clone(), sp.entry.clone().unwrap_or_else(|| "main".to_string()), sp.spec.clone().unwrap_or_default())),
                    },
                    None => SnapshotShader { ty: s.ty, source: s.compiled_source.clone(), spirv: None },
                }),
                _ => None,
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    let p = t.program_mut(name, "glLinkProgram")?;
    // (These describe the executable: a failed link keeps the one in use with its state, GL 4.6 section 7.3.)
    if result.is_ok() {
        if let Some(v) = part.no_vertex_stage {
            p.no_vertex_stage = v;
        }
        if let Some(v) = part.from_spirv {
            p.from_spirv = v;
        }
        if part.clear_xfb {
            p.xfb = None;
        }
    }
    let linked = match result {
        Ok(l) => l,
        Err(msg) => {
            p.info_log = msg;
            return Ok(());
        }
    };
    let Linked { stages, layout, xfb } = linked;
    p.xfb = xfb;
    p.uniform_data = vec![0u8; layout.default_block_size.max(0) as usize];
    p.sampler_records = None;
    for init in &layout.default_init {
        let off = init.offset.max(0) as usize;
        if off < p.uniform_data.len() {
            let n = init.data.len().min(p.uniform_data.len() - off);
            p.uniform_data[off..off + n].copy_from_slice(&init.data[..n]);
        }
    }
    p.uniform_version += 1;
    p.ubo_bindings = layout.uniform_blocks.iter().map(|b| b.binding).collect();
    p.ssbo_bindings = layout.storage_blocks.iter().map(|b| b.binding).collect();
    p.modules.clear();
    p.link_status = true;
    p.binary_retrievable = p.binary_retrievable_hint;
    p.link_generation += 1;
    p.from_binary = false;
    p.binary_snapshot = Some(ProgramBinarySnapshot {
        shaders: snapshot_shaders,
        attrib_bindings: p.attrib_bindings.iter().map(|(n, l)| (n.clone(), *l as u32)).collect(),
        frag_data_bindings: p.frag_data_bindings.iter().map(|(n, (l, i))| (n.clone(), *l as u32, *i as u32)).collect(),
        tf_varyings: p.tf_varyings.clone(),
        tf_mode: p.tf_mode,
        separable: p.separable,
    });
    let warnings: Vec<&str> = stages.values().flat_map(|s| s.warnings.iter().map(String::as_str)).filter(|w| !w.is_empty()).collect();
    p.info_log = if warnings.is_empty() { String::new() } else { format!("{}\n", warnings.join("\n")) };
    // Name -> location table.
    let mut names = std::collections::HashMap::new();
    for u in &layout.uniforms {
        if u.block_index >= 0 || u.location < 0 {
            continue;
        }
        if let Some(base) = u.name.strip_suffix("[0]") {
            names.insert(base.to_string(), u.location);
            for i in 0..u.size {
                names.insert(format!("{base}[{i}]"), u.location + i);
            }
        } else {
            names.insert(u.name.clone(), u.location);
        }
    }
    p.uniform_location_names = names;
    p.linked_stages = Locked::new(stages);
    p.layout = Some(Locked::new(Rc::new(layout)));
    Ok(())
}

impl Context {
    /// True if `program` is the program of an active transform feedback object (GL forbids relinking it).
    /// (TS `programInActiveXfb`: the default and every named transform feedback object.)
    pub(crate) fn program_in_active_xfb(&self, program: u32) -> bool {
        let x = &self.xfb;
        std::iter::once(&x.default).chain(x.objects.iter().map(|(_, o)| o)).any(|o| o.active && o.program == program)
    }

    /// Everything a link reads from the context.
    pub(crate) fn link_env(&mut self) -> LinkEnv {
        let settings = self.glsl_options();
        let ssbo_pnames = [
            (ShaderStage::Vertex, GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS, "GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS"),
            (ShaderStage::TessControl, GL_MAX_TESS_CONTROL_SHADER_STORAGE_BLOCKS, "GL_MAX_TESS_CONTROL_SHADER_STORAGE_BLOCKS"),
            (ShaderStage::TessEvaluation, GL_MAX_TESS_EVALUATION_SHADER_STORAGE_BLOCKS, "GL_MAX_TESS_EVALUATION_SHADER_STORAGE_BLOCKS"),
            (ShaderStage::Geometry, GL_MAX_GEOMETRY_SHADER_STORAGE_BLOCKS, "GL_MAX_GEOMETRY_SHADER_STORAGE_BLOCKS"),
            (ShaderStage::Fragment, GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS, "GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS"),
            (ShaderStage::Compute, GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, "GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS"),
        ];
        let ssbo_stage_limits = ssbo_pnames.iter().map(|(s, p, n)| (*s, self.get_limit(*p), *n)).collect();
        let native_es = self.is_native_es();
        LinkEnv {
            settings,
            compat: self.attribs.profile == Profile::Compatibility,
            native_es,
            default_es: self.programs.glsl_compile_options.default_es,
            max_vertex_attribs: self.vertex.limit as i64,
            max_uniform_locations: self.get_limit(GL_MAX_UNIFORM_LOCATIONS),
            max_uniform_components: self.max_uniform_components(),
            max_image_uniforms: self.max_image_uniforms(),
            max_storage_textures: self.adapter.limits().max_storage_textures_per_shader_stage as i64,
            storage_caps: gl_shader::image_codec::StorageCaps {
                tier1: self.adapter.features().has(gpu::Feature::TextureFormatsTier1),
                tier2: self.adapter.features().has(gpu::Feature::TextureFormatsTier2),
            },
            max_output_resources: self.get_limit(GL_MAX_COMBINED_SHADER_OUTPUT_RESOURCES),
            max_texture_units: if native_es { self.max_texture_units() } else { StageLimitsCombined::default() },
            max_combined_atomic_counters: MaxAtomicCounters {
                counters: self.get_limit(GL_MAX_COMBINED_ATOMIC_COUNTERS),
                buffers: self.get_limit(GL_MAX_COMBINED_ATOMIC_COUNTER_BUFFERS),
            },
            max_uniform_blocks: self.max_blocks(BlockKind::Uniform),
            max_storage_blocks: self.max_blocks(BlockKind::ShaderStorage),
            max_block_size: MaxBlockSize { ubo: self.get_limit(GL_MAX_UNIFORM_BLOCK_SIZE), ssbo: self.get_limit(GL_MAX_SHADER_STORAGE_BLOCK_SIZE) },
            max_xfb_separate_components: self.get_limit(GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS),
            ssbo_stage_limits,
            ssbo_combined_limit: self.get_limit(GL_MAX_COMBINED_SHADER_STORAGE_BLOCKS),
        }
    }

    /// `glLinkProgram`. A failed link is not a GL error: it clears `GL_LINK_STATUS` and fills the info log.
    pub fn link_program(&mut self, program: u32) -> GlResult<()> {
        // EXT_mesh_shader: a program with a mesh or task shader links into internal programs.
        if let Some(r) = self.mesh_link_program(program) {
            return r;
        }
        {
            let share = self.share_ref();
            let t = share.lock();
            t.program(program, "glLinkProgram")?;
        }
        let env = self.link_env();
        let in_xfb = self.program_in_active_xfb(program);
        self.programs.linking_program = program;
        let share = self.share_ref();
        let r = {
            let mut t = share.lock();
            crate::compile_stack::on_compiler_stack(|| link_program_body(&mut t, program, &env, in_xfb))
        };
        self.programs.linking_program = 0;
        r
    }

    /// `glUseProgram`.
    pub fn use_program(&mut self, program: u32) -> GlResult<()> {
        if self.xfb_unpaused() {
            return Err(GlError::invalid_operation("glUseProgram: transform feedback is active and not paused"));
        }
        // EXT_separate_shader_objects: glUseProgram makes the program current for every stage again.
        if self.programs.ext_sso_bound() {
            self.programs.current_pipeline = 0;
        }
        let share = self.share_ref();
        let mut t = share.lock();
        if program == 0 {
            self.programs.subroutine_sel.clear();
            let old = std::mem::take(&mut self.programs.current_program);
            release_use(&mut t, old);
            return Ok(());
        }
        let p = t.program_mut(program, "glUseProgram")?;
        if !p.link_status {
            return Err(GlError::invalid_operation("glUseProgram: program is not linked"));
        }
        self.programs.subroutine_sel.clear();
        let old = self.programs.current_program;
        self.programs.current_program = program;
        if old != program {
            p.use_count += 1;
            release_use(&mut t, old);
        }
        Ok(())
    }
}

/// A context stops using program `old`: a deleted program that no context uses any more is destroyed.
fn release_use(t: &mut ShareTables, old: u32) {
    if old == 0 {
        return;
    }
    let dead = match t.program_opt_mut(old) {
        Some(p) => {
            p.use_count = p.use_count.saturating_sub(1);
            p.delete_pending && p.use_count == 0
        }
        None => false,
    };
    if dead {
        t.destroy_program(old);
    }
}
