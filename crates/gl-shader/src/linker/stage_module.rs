//! Stage modules: binding helpers and the WGSL module text of one stage. Ports `src/glsl/linker/stage-module.ts`
//! (the binding helpers, half emulation and fp64 hoisting are in `stage_module_helpers.rs`).
use std::rc::Rc;
use std::sync::LazyLock;

use indexmap::IndexMap;
use regex::{Captures, Regex};

use super::geometry::geometry_entry;
use super::gl_support::{residency_function, sample_offset_function_wgsl_for, GL_ALWAYS};
use super::stage_module_helpers::*;
use super::types::*;
use super::varyings::spilled_varyings;
use super::vertex::{clip_epilogue, compute_entry, set_flat_legacy_colors, stage_epilogue, subgroup_entries, vertex_entry, vertex_outputs};
use super::fragment::fragment_entry;
use crate::builtins::image::image_wgsl_type;
use crate::image_codec::{buffered_image_code, image_codec_helper, memory_fence_decls, BufElem, BufferedImageCodeOptions, ImageScalar};
use crate::jsnum;
use crate::layout::emitter::BlockMemberIn;
use crate::pulling::{pulled_vertex_entry, CaptureConfig, PullBindings, PullEntryInput, PullIndex};
use crate::tessellation::{tcs_entry, tes_vertex_entry, TcsBindings, TesBindings, TesOutput};
use crate::translator::stage_types::{BlockResource, ImageAccessKind, ShaderStage, TranslatedStage};
use crate::translator::util::{sampler_wgsl_type, texture_wgsl_type};
use crate::types::{BlockLayout, GType, ImageType, SampledKind, ScalarKind, StructField, StructType};
use super::gl_support::LResult as Result;
use super::io::LinkError;

fn slot(binding: i64, kind: BindingKind, index: i64) -> BindingSlot {
    BindingSlot { binding, kind, index, writable: false, layer: None, storage: false, ms_layered: false, read_write: false }
}

fn bs_writable(binding: i64, kind: BindingKind, index: i64, writable: bool) -> BindingSlot {
    BindingSlot { writable, ..slot(binding, kind, index) }
}

/// Whether a vertex shader has side effects (storage buffer / image writes, atomics): WebGPU forbids
/// them in the vertex stage, so such a shader runs as a compute pass over the draw's vertices and
/// the draw reads the resulting vertex records (see PullConfig.cache).
pub fn vertex_side_effects(st: &TranslatedStage) -> bool {
    // (Subgroup operations exist in compute and fragment shaders only: vertex stages using them run as compute passes.)
    st.enables.contains("subgroups")
        || st.blocks.iter().any(|b| {
            let b = b.borrow();
            b.kind == crate::translator::stage_types::BlockKind::Ssbo && b.written
        })
        || st.images.iter().any(|im| im.borrow().access != ImageAccessKind::Read)
        || !st.atomic_counters.is_empty()
}

/// Whether the default uniform block is bound as a read-only storage buffer (larger than a uniform buffer binding).
pub fn default_block_in_storage(layout: &ProgramLayout, max_uniform_binding_size: Option<i64>) -> bool {
    layout.default_block_size > max_uniform_binding_size.unwrap_or(65536)
}

fn to_u32(v: i64) -> u32 {
    v as u32
}

/// Vertex module of a draw reading vertex records written by a side-effect pass (no shader body).
pub fn cached_vertex_module(layout: &ProgramLayout, st: &TranslatedStage, opts: &ModuleOptions) -> Result<StageModule> {
    let g = opts.group;
    let clip_builtin = opts.clip_distances_builtin && st.builtin_outputs.contains("gl_ClipDistance");
    let storage = default_block_in_storage(layout, opts.max_uniform_binding_size);
    let pull = opts.pull.as_ref().ok_or_else(|| LinkError::new("cached vertex module without pull"))?;
    let outputs = vertex_outputs(st, opts.varyings.as_ref().unwrap_or(&layout.varyings))?;
    let entry = pulled_vertex_entry(
        pull,
        &PullEntryInput {
            capture: None,
            st,
            attrib_location: Box::new(|_| 0),
            outputs: outputs.iter().map(super::vertex::pull_output).collect(),
            extras: opts.extras.clone().unwrap_or_default(),
            bindings: PullBindings { pull: 1, slots: vec![], index: None, cache: Some(2) },
            group: to_u32(g),
            io_leaves: Box::new(super::vertex::pulling_leaves),
            epilogue: Box::new(clip_epilogue),
            clip_distances: clip_builtin,
        },
    )?;
    let mut parts: Vec<String> = Vec::new();
    if clip_builtin {
        parts.push("enable clip_distances;".to_string());
    }
    parts.push(COMMON_WGSL.to_string());
    parts.push("struct _WPTV { _w_hdr: _WHeader }".to_string());
    parts.push(format!("@group({g}) @binding(0) var{} _u: _WPTV;", if storage { "<storage, read>" } else { "<uniform>" }));
    parts.push(entry);
    let code = crate::tag_wgsl!(
        "vertex stage that reads the vertex records an earlier compute pass wrote (a draw whose geometry or tessellation \
         shader, or transform feedback, ran first), with the clip-space epilogue and the Twilight draw header.",
        parts.join("\n"),
        also = &["crates/gl-shader/src/pulling/entry.rs", "crates/gl-shader/src/linker/vertex.rs", "crates/gl-shader/src/linker/types.rs"]
    );
    let mut default = slot(0, BindingKind::Default, 0);
    default.storage = storage;
    Ok(StageModule {
        stage: ShaderStage::Vertex,
        code,
        entry_point: "main".to_string(),
        bindings: vec![default, slot(1, BindingKind::Pull, 0), slot(2, BindingKind::Vcache, 0)],
        draw_records: 0,
        reads_default: true,
    })
}

/// One region of [`atomic_pack_layout`].
#[derive(Clone, Debug, PartialEq)]
pub struct AtomicPackRegion {
    pub index: i64,
    pub wgsl_var: String,
    pub offset: i64,
    pub size: i64,
}

/// Layout of a stage's atomic counter buffers packed into one storage buffer (ModuleOptions.atomicPack): the
/// byte offset of each buffer's counters (layout.atomicCounterBuffers index) and the total size.
pub fn atomic_pack_layout(layout: &ProgramLayout, stage: ShaderStage) -> (Vec<AtomicPackRegion>, i64) {
    let mut regions = Vec::new();
    let mut size = 0;
    for (index, ac) in layout.atomic_counter_buffers.iter().enumerate() {
        for v in &ac.vars {
            if v.stage != stage {
                continue;
            }
            let n = 4.max(((ac.data_size as f64) / 4.0).ceil() as i64 * 4);
            regions.push(AtomicPackRegion { index: index as i64, wgsl_var: v.wgsl_var.clone(), offset: size, size: n });
            size += n;
        }
    }
    (regions, 4.max(size))
}

/// The source files besides this one that write the module text of `stage`: the entry point generator, the shared
/// declarations and the translator of the application's shader.
pub fn stage_sources(stage: ShaderStage) -> &'static [&'static str] {
    match stage {
        ShaderStage::Vertex | ShaderStage::TessEvaluation | ShaderStage::TessControl => &[
            "crates/gl-shader/src/linker/vertex.rs",
            "crates/gl-shader/src/linker/types.rs",
            "crates/gl-shader/src/linker/stage_module_helpers.rs",
            "crates/gl-shader/src/translator/",
        ],
        ShaderStage::Fragment => &[
            "crates/gl-shader/src/linker/fragment.rs",
            "crates/gl-shader/src/linker/fragment_outputs.rs",
            "crates/gl-shader/src/linker/types.rs",
            "crates/gl-shader/src/linker/stage_module_helpers.rs",
            "crates/gl-shader/src/translator/",
        ],
        ShaderStage::Geometry => &[
            "crates/gl-shader/src/linker/geometry.rs",
            "crates/gl-shader/src/linker/types.rs",
            "crates/gl-shader/src/linker/stage_module_helpers.rs",
            "crates/gl-shader/src/translator/",
        ],
        ShaderStage::Compute => &[
            "crates/gl-shader/src/linker/vertex.rs",
            "crates/gl-shader/src/linker/types.rs",
            "crates/gl-shader/src/linker/stage_module_helpers.rs",
            "crates/gl-shader/src/translator/",
        ],
    }
}

/// Generate the full WGSL module for one stage of a program.
pub fn build_stage_module(layout: &ProgramLayout, st: &TranslatedStage, opts: &ModuleOptions) -> Result<StageModule> {
    let mut m = build_stage_module_text(layout, st, opts)?;
    if st.enables.contains("_f16emu") {
        m.code = emulate_half(&m.code);
    }
    m.code = crate::tag_wgsl!(
        &format!(
            "{} stage of an application's GL program (GLSL, ESSL, SPIR-V, ARB assembly or fixed-function state), translated to WGSL \
             and wrapped with the Twilight draw header, resource bindings and entry point.",
            st.stage.as_str()
        ),
        m.code,
        also = stage_sources(st.stage)
    );
    Ok(m)
}

fn find_block(st: &TranslatedStage, wgsl_var: &str) -> Result<Rc<std::cell::RefCell<BlockResource>>> {
    st.blocks
        .iter()
        .find(|x| x.borrow().wgsl_var == wgsl_var)
        .cloned()
        .ok_or_else(|| LinkError::new("Cannot read properties of undefined (reading 'readonly')"))
}

fn contains(list: &Option<Vec<i64>>, i: i64) -> bool {
    list.as_ref().is_some_and(|l| l.contains(&i))
}

fn get<'a, V>(m: &'a Option<std::collections::BTreeMap<i64, V>>, k: i64) -> Option<&'a V> {
    m.as_ref().and_then(|m| m.get(&k))
}

fn image_scalar(s: SampledKind) -> ImageScalar {
    match s {
        SampledKind::Float => ImageScalar::Float,
        SampledKind::Int => ImageScalar::Int,
        SampledKind::Uint => ImageScalar::Uint,
    }
}

pub fn build_stage_module_text(layout: &ProgramLayout, st: &TranslatedStage, opts: &ModuleOptions) -> Result<StageModule> {
    set_flat_legacy_colors(opts.flat_legacy_colors);
    if matches!(st.stage, ShaderStage::Vertex | ShaderStage::TessEvaluation | ShaderStage::Geometry) && opts.pull.as_ref().is_some_and(|p| p.cache) {
        return cached_vertex_module(layout, st, opts);
    }
    let g = opts.group;
    let mut lines: Vec<String> = Vec::new();
    let mut pools_declared: Vec<u8> = Vec::new();
    let mut pool_atomics: Vec<(String, String)> = Vec::new();
    let mut bindings: Vec<BindingSlot> = Vec::new();
    let mut enables: Vec<String> = st.enables.iter().filter(|e| *e != "diagnostic" && !e.starts_with('_')).cloned().collect();
    // Dual-source blending (an output with index 1, written as @blend_src(1)).
    if st.stage == ShaderStage::Fragment && !opts.dual_emulated && layout.frag_outputs.iter().any(|o| o.index != 0) && !enables.iter().any(|e| e == "dual_source_blending") {
        enables.push("dual_source_blending".to_string());
    }
    for e in &enables {
        lines.push(format!("enable {e};"));
    }
    lines.push("diagnostic(off, derivative_uniformity);".to_string());
    // ARB_shader_ballot results are defined for the active invocations, also in divergent control flow.
    if enables.iter().any(|e| e == "subgroups") {
        lines.push("diagnostic(off, subgroup_uniformity);".to_string());
    }
    let mut binding: i64 = 0;

    // Default uniform block.
    let own_members: Vec<(&DefaultMember, GType)> = layout
        .default_members
        .iter()
        .filter(|m| m.offset >= 0 && st.default_uniforms.iter().any(|u| u.borrow().name == m.decl.name))
        .map(|m| (m, m.decl.storage_type.clone().unwrap_or_else(|| m.decl.ty.clone())))
        .collect();
    // Fragment entries read the sample count from the draw header for sample / centroid interpolation and
    // gl_SampleMask (single-sampled framebuffers ignore it).
    let frag_header = opts.extras.as_ref().is_some_and(|e| e.clip_distance_discard) || st.stage == ShaderStage::Fragment
        && (opts.sample_shading
            || st.builtin_outputs.contains("gl_SampleMask")
            || st.builtin_inputs.contains("gl_SamplePosition")
            || st.inputs.iter().any(|v| v.borrow().sampling.is_some())
            // (gl_FragCoord is moved by where the pass's part of the target starts: header h, see `draw/tiles.rs`.)
            || st.builtin_inputs.contains("gl_FragCoord")
            // The compatibility alpha test reads its reference value from the draw header.
            || opts.alpha_test.is_some_and(|a| a != GL_ALWAYS && a != super::gl_support::GL_NEVER)
            // gl_FragDepth writers map the depth range themselves when the viewport does not (`fragment_outputs::depth_range_map`).
            || (st.writes_frag_depth && !st.early_fragment_tests && opts.depth_clamp.is_none())
            // The fragment-stage polygon offset reads its factor, constant and clamp from the draw header
            // (`fragment_outputs::polygon_offset_stmts_with`).
            || opts.polygon_offset.is_some());
    let need_default = st.uses_default_block || !own_members.is_empty() || st.stage == ShaderStage::Vertex || st.stage == ShaderStage::TessEvaluation || frag_header;
    let mut default_struct = String::new();
    let default_storage = default_block_in_storage(layout, opts.max_uniform_binding_size);
    let mut draw_records: i64 = 0;
    if need_default {
        let mut block_members: Vec<BlockMemberIn> = own_members
            .iter()
            .map(|(m, ty)| BlockMemberIn { offset: Some(m.offset), exclude_opaque: true, ..BlockMemberIn::new(m.decl.name.clone(), ty.clone()) })
            .collect();
        if !layout.samplers.is_empty() && !st.samplers.is_empty() {
            let f = |n: &str, t: GType| StructField { name: n.to_string(), ty: t, precision: None };
            let smp = GType::Struct(Rc::new(StructType {
                name: "_WSmpState".to_string(),
                fields: vec![f("border", GType::Vector(ScalarKind::Float, 4)), f("p", GType::Vector(ScalarKind::Int, 4)), f("l", GType::Vector(ScalarKind::Float, 4))],
            }));
            block_members.push(BlockMemberIn { offset: Some(layout.sampler_state_offset), internal: true, ..BlockMemberIn::new("_w_smp", GType::array(smp, layout.samplers.len() as i64)) });
        }
        let stated = |im: &ProgramImage| im.buffered || im.size_only || im.ty.dim == crate::types::SamplerDim::Buffer || im.ty.ms;
        let stated_st = |im: &ImageType, buffered: bool, size_only: bool| buffered || size_only || im.dim == crate::types::SamplerDim::Buffer || im.ms;
        if layout.images.iter().any(stated) && st.images.iter().any(|im| {
            let im = im.borrow();
            stated_st(&im.ty, im.buffered, im.size_only)
        }) {
            block_members.push(BlockMemberIn {
                offset: Some(layout.image_state_offset),
                internal: true,
                ..BlockMemberIn::new("_w_img", GType::array(GType::Vector(ScalarKind::Uint, 4), layout.images.len() as i64))
            });
        }
        let sub_n = st.subroutines.as_ref().map(|s| s.num_locations).unwrap_or(0);
        if sub_n != 0 {
            block_members.push(BlockMemberIn {
                offset: Some(layout.subroutine_state_offset + layout.subroutine_base.get(&st.stage).copied().unwrap_or(0) * 16),
                internal: true,
                ..BlockMemberIn::new("_w_sub", GType::array(GType::Vector(ScalarKind::Uint, 4), sub_n))
            });
        }
        let built = st.layout_emitter.borrow_mut().block_struct("_wDefaultBlock", &block_members, BlockLayout::Std140, DRAW_HEADER_BYTES)?;
        default_struct = built.text;
        // Pad the struct to the full block size so both stages agree on the binding size.
        if built.size < layout.default_block_size && default_struct.ends_with(",\n}") {
            let n = jsnum::fmt((layout.default_block_size - built.size) as f64 / 16.0);
            let cut = default_struct.len() - 3;
            default_struct = format!("{},\n  _w_tail: array<vec4<u32>, {n}>,\n}}", &default_struct[..cut]);
        }
        // Per-draw records: the struct's size (its array stride) must be the block size the context places them by.
        let struct_size = if built.size < layout.default_block_size && default_struct.contains("_w_tail") { layout.default_block_size } else { built.size };
        let stride = (layout.default_block_size + 15) / 16 * 16;
        if let Some(r) = opts.draw_records {
            if !default_storage && matches!(st.stage, ShaderStage::Vertex | ShaderStage::Fragment) && opts.pull.is_none() && opts.capture.is_none() && (struct_size + 15) / 16 * 16 == stride && r.count >= 1 && (st.stage == ShaderStage::Vertex || opts.default_group.is_some()) {
                draw_records = r.count;
            }
        }
        let decl = |at: String| -> String {
            if draw_records > 0 {
                format!("{at} var<uniform> _ua: array<_wDefaultBlock, {draw_records}>;\nvar<private> _wrec: u32;\nvar<private> _wrecon: bool;")
            } else {
                format!("{at} var{} _u: _wDefaultBlock;", if default_storage { "<storage, read>" } else { "<uniform>" })
            }
        };
        match opts.default_group.filter(|_| !default_storage) {
            // (Another stage's module binds it: no binding of this stage's group; its numbers stay as they are.)
            Some(dg) => lines.push(decl(format!("@group({dg}) @binding(0)"))),
            None => {
                lines.push(decl(format!("@group({g}) @binding({binding})")));
                let mut s = slot(binding, BindingKind::Default, 0);
                s.storage = default_storage;
                bindings.push(s);
            }
        }
        binding += 1;
    }
    // Internal uniform buffers of the module: default block, pull parameters, GS / tessellation parameters.
    let internal_uniforms = i64::from(need_default && !default_storage)
        + i64::from(st.stage == ShaderStage::Vertex && opts.pull.is_some())
        + i64::from(matches!(st.stage, ShaderStage::Geometry | ShaderStage::TessControl | ShaderStage::TessEvaluation));
    let mut uniform_slots = opts.max_uniform_buffers.unwrap_or(12) - internal_uniforms;
    for (i, b) in layout.uniform_blocks.iter().enumerate() {
        for v in &b.vars {
            if v.stage != st.stage {
                continue;
            }
            let res = find_block(st, &v.wgsl_var)?;
            let storage = uniform_slots <= 0;
            uniform_slots -= 1;
            lines.push(format!("@group({g}) @binding({binding}) var{} {}: {};", if storage { "<storage, read>" } else { "<uniform>" }, v.wgsl_var, res.borrow().struct_name));
            let mut s = slot(binding, BindingKind::Ubo, i as i64);
            s.storage = storage;
            bindings.push(s);
            binding += 1;
        }
    }
    // A vertex / tessellation evaluation shader with side effects only runs as a compute pass
    // (capture), where writes are allowed.
    let can_write = (st.stage != ShaderStage::Vertex && st.stage != ShaderStage::TessEvaluation)
        || opts.capture.is_some()
        || opts.tes.as_ref().is_some_and(|t| t.capture.is_some() || t.xfb.is_some());
    let block_written = |wgsl_var: &str| -> Result<bool> {
        let res = find_block(st, wgsl_var)?;
        let r = res.borrow();
        Ok(can_write && !r.readonly && r.written)
    };
    let mut written_groups: std::collections::BTreeSet<i64> = Default::default();
    for (i, b) in layout.storage_blocks.iter().enumerate() {
        if let Some(g2) = get(&opts.ssbo_groups, i as i64) {
            let mut any = false;
            for v in &b.vars {
                if v.stage == st.stage && block_written(&v.wgsl_var)? {
                    any = true;
                    break;
                }
            }
            if any {
                written_groups.insert(*g2);
            }
        }
    }
    // Blocks sharing another block's binding (ssboAliases): only when both have the same WGSL type (and atomic forms).
    let struct_text = |name: &str| -> Option<String> {
        let re = Regex::new(&format!(r"struct {} \{{([^}}]*)\}}", regex::escape(name))).ok()?;
        re.captures(&st.body).map(|c| c[1].to_string())
    };
    let ssbo_var = |i: i64| -> Option<&BlockVar> { if i < 0 { None } else { layout.storage_blocks.get(i as usize)?.vars.iter().find(|v| v.stage == st.stage) } };
    let mut ssbo_alias: IndexMap<i64, i64> = IndexMap::new();
    // Aliases of another type: both blocks one runtime array of 32-bit elements of one width, accessed by element (the
    // alias's accesses bitcast the carrier's elements; the carrier is the integer one: float stores need not keep bits).
    let mut ssbo_bitcast: IndexMap<i64, (RawArrayBlock, RawArrayBlock)> = IndexMap::new();
    if let Some(al) = &opts.ssbo_aliases {
        for (&j, &i) in al {
            let (Some(vj), Some(vi)) = (ssbo_var(j), ssbo_var(i)) else { continue };
            if layout.storage_blocks[j as usize].vars.len() != 1 || layout.storage_blocks[i as usize].vars.len() != 1 {
                continue;
            }
            // (A block that is itself an alias has no binding to stand for others.)
            if ssbo_alias.contains_key(&i) {
                continue;
            }
            let rj = st.blocks.iter().find(|x| x.borrow().wgsl_var == vj.wgsl_var);
            let ri = st.blocks.iter().find(|x| x.borrow().wgsl_var == vi.wgsl_var);
            let tj = rj.and_then(|r| struct_text(&r.borrow().struct_name));
            let ti = ri.and_then(|r| struct_text(&r.borrow().struct_name));
            if tj.is_some() && tj == ti {
                ssbo_alias.insert(j, i);
                continue;
            }
            let (Some(aj), Some(ai)) = (tj.as_deref().and_then(raw_array_block), ti.as_deref().and_then(raw_array_block)) else { continue };
            let swap = ai.scalar == "f32" && aj.scalar != "f32" && !ssbo_alias.values().any(|&v| v == i);
            let (alias, carrier, ab, cb, va, vc) = if swap { (i, j, ai, aj, vi, vj) } else { (j, i, aj, ai, vj, vi) };
            if bitcast_alias_rewrite(&st.body, &va.wgsl_var, &ab, &vc.wgsl_var, &cb).is_some() {
                ssbo_alias.insert(alias, carrier);
                ssbo_bitcast.insert(alias, (ab, cb));
            }
        }
    }
    let mut alias_written: std::collections::BTreeSet<i64> = Default::default();
    for (&j, &i) in &ssbo_alias {
        if let Some(vj) = ssbo_var(j) {
            if block_written(&vj.wgsl_var)? {
                alias_written.insert(i);
            }
        }
    }
    let mut pooled_blocks: Vec<(String, String, u64, u64)> = Vec::new();
    let mut pool_binding: Option<i64> = None;
    for (i, b) in layout.storage_blocks.iter().enumerate() {
        let i = i as i64;
        if ssbo_alias.contains_key(&i) {
            continue;
        }
        for v in &b.vars {
            if v.stage != st.stage {
                continue;
            }
            let res = find_block(st, &v.wgsl_var)?;
            if let Some(&(bytes, at)) = opts.block_pool.as_ref().and_then(|m| m.get(&i)) {
                if pool_binding.is_none() {
                    pool_binding = Some(binding);
                    bindings.push(bs_writable(binding, BindingKind::Blockpool, 0, can_write));
                    binding += 1;
                }
                pooled_blocks.push((v.wgsl_var.clone(), res.borrow().struct_name.clone(), bytes, at));
                continue;
            }
            // Blocks the stage never writes bind read-only: GL lets one buffer range back several blocks, which WebGPU only
            // allows for read-only bindings (writable storage bindings must not alias). Unless another block of their
            // buffer is written (ssboGroups): ranges of one buffer then all bind read-write.
            let grp = get(&opts.ssbo_groups, i);
            let writable = block_written(&v.wgsl_var)? || alias_written.contains(&i) || (can_write && grp.is_some_and(|g| written_groups.contains(g)));
            lines.push(format!("@group({g}) @binding({binding}) var<storage, {}> {}: {};", if writable { "read_write" } else { "read" }, v.wgsl_var, res.borrow().struct_name));
            bindings.push(bs_writable(binding, BindingKind::Ssbo, i, writable));
            binding += 1;
        }
    }
    let mut large_vars: Vec<(String, super::types::LargeSampler, char, bool, bool)> = Vec::new();
    for (i, s) in layout.samplers.iter().enumerate() {
        let i = i as i64;
        for v in &s.vars {
            if v.stage != st.stage {
                continue;
            }
            if s.ty.ms {
                let layered = s.ty.arrayed || contains(&opts.ms_layered, i);
                lines.extend(ms_sampler_binding(&v.tex_var, s.ty.s, g, binding, layered, i as usize, contains(&opts.ms_sign_flip, i)));
                let mut sl = slot(binding, BindingKind::Texture, i);
                sl.ms_layered = layered;
                bindings.push(sl);
                binding += 1;
            } else {
                lines.push(format!("@group({g}) @binding({binding}) var {}: {};", v.tex_var, texture_wgsl_type(&s.ty)?));
                bindings.push(slot(binding, BindingKind::Texture, i));
                binding += 1;
            }
            lines.push(format!("@group({g}) @binding({binding}) var {}: {};", v.smp_var, sampler_wgsl_type(&s.ty)));
            bindings.push(slot(binding, BindingKind::Sampler, i));
            binding += 1;
            if st.sparse_tex.as_ref().is_some_and(|t| t.contains(&v.tex_var)) {
                // ARB_sparse_texture2 lookups: the page residency record of the bound texture (see sparse.ts).
                lines.push(format!("@group({g}) @binding({binding}) var<storage, read> _wrb_{}: array<u32>;", v.tex_var));
                lines.push(residency_function(&format!("_wres_{}", v.tex_var), &format!("_wrb_{}", v.tex_var)));
                bindings.push(slot(binding, BindingKind::Sparseres, i));
                binding += 1;
            }
            let faces_marker = format!("/*@cubefaces:{}*/", v.tex_var);
            // (The border store of a cube map filtered face by face, declared with its faces' view.)
            let mut bt_declared = false;
            if has_word(&st.body, &format!("_wns_{}", v.tex_var)) || st.body.contains(&faces_marker) {
                let on = contains(&opts.ns_cube, i);
                let faces = on || st.body.contains(&faces_marker);
                let seamless = contains(&opts.ns_cube_seamless, i);
                // Stored border texels of a cube map (not an array) filtered face by face: read by the faces' lookups
                // (`ns_cube_border_helpers`, which the translator registered for such samplers).
                let cube_bt = on && !seamless && !s.ty.arrayed && s.ty.dim == crate::types::SamplerDim::Cube && contains(&opts.border_texels, i);
                lines.extend(cube_face_binding(&v.tex_var, s.ty.shadow, g, binding, on, faces, seamless, cube_bt));
                if faces {
                    bindings.push(slot(binding, BindingKind::Cubefaces, i));
                    binding += 1;
                }
                if cube_bt {
                    lines.push(format!("@group({g}) @binding({binding}) var {}_bt: texture_2d_array<f32>;", v.tex_var));
                    bindings.push(slot(binding, BindingKind::Bordertex, i));
                    binding += 1;
                    bt_declared = true;
                }
            }
            if has_word(&st.body, &format!("_wbt_{}", v.tex_var)) {
                // (Cube maps: only with the faces' view of the non-seamless variant.)
                let on = contains(&opts.border_texels, i) && (s.ty.dim != crate::types::SamplerDim::Cube || contains(&opts.ns_cube, i));
                let gather = has_word(&st.body, &format!("_wbtg_{}", v.tex_var));
                let decl = format!("var {}_bt:", v.tex_var);
                lines.extend(border_texel_binding(&v.tex_var, &s.ty, g, binding, on, gather).into_iter().filter(|l| !(bt_declared && l.contains(&decl))));
                if on && !bt_declared {
                    bindings.push(slot(binding, BindingKind::Bordertex, i));
                    binding += 1;
                }
            }
            // A texture held in pieces: each piece bound (`large_sampler.rs`), the lookups made by hand after the module is put together.
            if let Some(ls) = opts.large_samplers.as_ref().and_then(|v| v.iter().find(|l| l.index == i)) {
                let kind = if s.ty.shadow {
                    'd'
                } else {
                    match s.ty.s {
                        crate::types::SampledKind::Int => 'i',
                        crate::types::SampledKind::Uint => 'u',
                        _ => 'f',
                    }
                };
                for k in 0..ls.pieces.len() {
                    lines.push(format!("@group({g}) @binding({binding}) var {}_lp{k}: {};", v.tex_var, super::large_sampler::piece_type(kind)));
                    let mut sl = slot(binding, BindingKind::Largepiece, i);
                    sl.layer = Some(k as i64);
                    bindings.push(sl);
                    binding += 1;
                }
                // (Integer cube maps are 2D arrays of their faces.)
                let float_cube = s.ty.dim == crate::types::SamplerDim::Cube && s.ty.s == crate::types::SampledKind::Float;
                large_vars.push((v.tex_var.clone(), ls.clone(), kind, s.ty.arrayed || (s.ty.dim == crate::types::SamplerDim::Cube && !float_cube), float_cube));
            }
        }
    }
    let mut helper_uses: Vec<String> = Vec::new();
    // State record of a buffer-backed image of the stage (memory barrier fences, see memoryFenceDecls).
    let mut fence_buf: Option<String> = None;
    for (i, im) in layout.images.iter().enumerate() {
        let i = i as i64;
        for v in &im.vars {
            if v.stage != st.stage {
                continue;
            }
            if im.size_only {
                continue;
            }
            // Image array elements the stage never uses are not bound (unused elements of an array keep the default
            // unit 0), unless a used image is an alias of this one (imageAliases, or imageBufAliases for buffer-backed images: it stands for them).
            let used = |wv: &str| has_word(&st.body, wv);
            let alias_used = opts
                .image_aliases
                .iter()
                .flatten()
                .chain(opts.image_buf_aliases.iter().flatten())
                .any(|(&j, &t)| t == i && layout.images.get(j as usize).is_some_and(|x| x.vars.iter().any(|x| x.stage == st.stage && used(&x.wgsl_var))));
            if !used(&v.wgsl_var) && !alias_used {
                continue;
            }
            // Residency guard of stores / atomics (texel x, y and layer or depth z of the image binding).
            if let Some(sp) = get(&opts.sparse_images, i) {
                lines.push(format!("@group({g}) @binding({binding}) var<storage, read> _wrbi_{}: array<u32>;", v.wgsl_var));
                lines.push(residency_function(&format!("_wresi_{}", v.wgsl_var), &format!("_wrbi_{}", v.wgsl_var)));
                bindings.push(slot(binding, BindingKind::Sparseresimg, i));
                binding += 1;
                // Multisample images are layered per sample (layer * 4 + sample).
                let z = if im.ty.ms { "z / 4i" } else { "z" };
                lines.push(format!("fn _wgi_{0}(x: i32, y: i32, z: i32) -> bool {{ return _wresi_{0}({1}i, x, y, {z} + {2}i); }}", v.wgsl_var, sp.level, sp.layer));
            } else {
                lines.push(format!("fn _wgi_{}(x: i32, y: i32, z: i32) -> bool {{ return true; }}", v.wgsl_var));
            }
            if let Some(&(pool, first)) = opts.image_pool.as_ref().and_then(|m| m.get(&i)).filter(|_| im.buffered) {
                // (The pools of the images: the same words as below, past the images before this one.)
                let name = ["_wi_pool", "_wi_pooli", "_wi_poolr"][usize::from(pool)];
                if !pools_declared.contains(&pool) {
                    pools_declared.push(pool);
                    lines.push(match pool {
                        0 => format!("@group({g}) @binding({binding}) var<storage, read_write> {name}: array<atomic<u32>>;"),
                        1 => format!("@group({g}) @binding({binding}) var<storage, read_write> {name}: array<atomic<i32>>;"),
                        _ => format!("@group({g}) @binding({binding}) var<storage, read> {name}: array<u32>;"),
                    });
                    bindings.push(bs_writable(binding, BindingKind::Imagepool, i64::from(pool), pool != 2));
                    binding += 1;
                }
                let codec = get(&opts.image_codecs, i).cloned().unwrap_or_else(|| im.format.clone());
                let declared = if im.formatless { codec.clone() } else { im.format.clone() };
                let state = format!("_u._w_img[{i}u]");
                let base = format!("{first}u");
                let hc = buffered_image_code(&BufferedImageCodeOptions {
                    v: &v.wgsl_var,
                    buf: name,
                    elem: if pool == 1 { BufElem::I32 } else { BufElem::U32 },
                    atomic: pool != 2,
                    codec: &codec,
                    declared: &declared,
                    s: image_scalar(im.ty.s),
                    state: &state,
                    base: &base,
                    load: st.body.contains(&format!("_wil_{}(", v.wgsl_var)),
                    store: st.body.contains(&format!("_wis_{}(", v.wgsl_var)),
                    chunks: None,
                });
                lines.extend(hc.code);
                for u in hc.uses {
                    if !helper_uses.contains(&u) {
                        helper_uses.push(u);
                    }
                }
                if need_default && fence_buf.is_none() {
                    fence_buf = Some(format!("_u._w_img[{i}u]"));
                }
                pool_atomics.push((format!("&{}[", v.wgsl_var), format!("&{name}[{base} + ")));
                continue;
            }
            if im.buffered {
                // Texels in a storage buffer (image-codec.ts): 32-bit atomics when writable, plain words when read-only.
                let ai = get(&opts.image_buf_aliases, i).copied();
                let owner = match ai {
                    Some(a) => layout.images.get(a as usize).ok_or_else(|| LinkError::new("Cannot read properties of undefined (reading 'vars')"))?,
                    None => im,
                };
                let owner_var = ai.and_then(|_| owner.vars.iter().find(|x| x.stage == st.stage).map(|x| x.wgsl_var.clone()));
                let key = ai.unwrap_or(i);
                let writable = owner.access != ImageAccessKind::Read
                    || layout.images.iter().enumerate().any(|(j, x)| get(&opts.image_buf_aliases, j as i64) == Some(&key) && x.access != ImageAccessKind::Read);
                let elem = if owner.format == "r32sint" && writable { "i32" } else { "u32" };
                let buf = owner_var.unwrap_or_else(|| v.wgsl_var.clone());
                // (An image larger than one storage buffer binding: its words in several, the `layer` of the binding slot their index.)
                let chunks = get(&opts.image_chunks, key).copied();
                if buf == v.wgsl_var {
                    for c in 0..chunks.map_or(1, |c| c.0) {
                        let name = if c == 0 { v.wgsl_var.clone() } else { format!("{}_k{c}", v.wgsl_var) };
                        lines.push(if writable {
                            format!("@group({g}) @binding({binding}) var<storage, read_write> {name}: array<atomic<{elem}>>;")
                        } else {
                            format!("@group({g}) @binding({binding}) var<storage, read> {name}: array<u32>;")
                        });
                        let mut s = bs_writable(binding, BindingKind::Imagebuf, i, writable);
                        if c > 0 {
                            s.layer = Some(i64::from(c));
                        }
                        bindings.push(s);
                        binding += 1;
                    }
                }
                let codec = get(&opts.image_codecs, i).cloned().unwrap_or_else(|| im.format.clone());
                let declared = if im.formatless { codec.clone() } else { im.format.clone() };
                let state = format!("_u._w_img[{i}u]");
                let hc = buffered_image_code(&BufferedImageCodeOptions {
                    v: &v.wgsl_var,
                    buf: &buf,
                    elem: if elem == "i32" { BufElem::I32 } else { BufElem::U32 },
                    atomic: writable,
                    codec: &codec,
                    declared: &declared,
                    s: image_scalar(im.ty.s),
                    state: &state,
                    base: "",
                    load: st.body.contains(&format!("_wil_{}(", v.wgsl_var)),
                    store: st.body.contains(&format!("_wis_{}(", v.wgsl_var)),
                    chunks,
                });
                lines.extend(hc.code);
                for u in hc.uses {
                    if !helper_uses.contains(&u) {
                        helper_uses.push(u);
                    }
                }
                if need_default && fence_buf.is_none() {
                    fence_buf = Some(format!("_u._w_img[{i}u]"));
                }
                continue;
            }
            if opts.image_aliases.as_ref().is_some_and(|m| m.contains_key(&i)) {
                continue;
            }
            let access = if contains(&opts.image_read_write, i) { ImageAccessKind::ReadWrite } else { im.access };
            let fmt = get(&opts.image_formats, i).cloned().unwrap_or_else(|| im.format.clone());
            lines.push(format!("@group({g}) @binding({binding}) var {}: {};", v.wgsl_var, image_wgsl_type(&im.ty, &fmt, access.as_str())));
            let mut sl = bs_writable(binding, BindingKind::Image, i, access != ImageAccessKind::Read);
            sl.read_write = access != im.access;
            bindings.push(sl);
            binding += 1;
        }
    }
    for u in &helper_uses {
        lines.push(image_codec_helper(u).unwrap_or("").to_string());
    }
    // (Coherent buffer members without buffer-backed images: the reserved header word e.w, zero, is the fence source.)
    // (And the float operations of constants, which mix in the zero of `_w_fsrc()` for the compiler: see `SpirvFrontend::fcmp`.)
    if fence_buf.is_some() || st.images.iter().any(|im| im.borrow().buffered) || st.coherent_fence || st.body.contains("_w_fsrc()") {
        let zero = if st.coherent_fence && need_default { Some("bitcast<u32>(_u._w_hdr.e.w)") } else { None };
        lines.extend(memory_fence_decls(fence_buf.as_deref(), zero));
    }
    let mut packed_atomics: Vec<String> = Vec::new();
    let mut atomic_renames: Vec<(String, String)> = Vec::new();
    if opts.atomic_pack {
        let (regions, _) = atomic_pack_layout(layout, st.stage);
        lines.push(format!("@group({g}) @binding({binding}) var<storage, read_write> _wacpack: array<atomic<u32>>;"));
        bindings.push(bs_writable(binding, BindingKind::Atomicpack, 0, true));
        binding += 1;
        for r in &regions {
            lines.push(format!("const _wacb_{} = {};", r.wgsl_var, jsnum::fmt(r.offset as f64 / 4.0)));
            packed_atomics.push(r.wgsl_var.clone());
        }
    } else {
        for (i, ac) in layout.atomic_counter_buffers.iter().enumerate() {
            let i = i as i64;
            for v in &ac.vars {
                if v.stage != st.stage {
                    continue;
                }
                let bias = get(&opts.atomic_bias, i).copied().unwrap_or(0);
                if let Some(&to) = get(&opts.atomic_aliases, i) {
                    // Declared by the buffer whose binding it shares (its variable stands for this one, see below).
                    lines.push(format!("const _wacb_{} = {bias};", v.wgsl_var));
                    let tv = layout.atomic_counter_buffers.get(to as usize).and_then(|b| b.vars.iter().find(|x| x.stage == st.stage)).map(|x| x.wgsl_var.clone());
                    if let Some(tv) = tv {
                        atomic_renames.push((v.wgsl_var.clone(), tv));
                    }
                    continue;
                }
                lines.push(format!("@group({g}) @binding({binding}) var<storage, read_write> {}: array<atomic<u32>>;", v.wgsl_var));
                lines.push(format!("const _wacb_{} = {bias};", v.wgsl_var));
                bindings.push(bs_writable(binding, BindingKind::Atomic, i, true));
                binding += 1;
            }
        }
    }

    let mut pull_bindings: Option<PullBindings> = None;
    if st.stage == ShaderStage::Vertex {
        if let Some(pull) = &opts.pull {
            let pb = binding;
            binding += 1;
            bindings.push(slot(pb, BindingKind::Pull, 0));
            let mut slots: Vec<u32> = Vec::new();
            for i in 0..pull.slots as i64 {
                slots.push(binding as u32);
                bindings.push(slot(binding, BindingKind::Vbuf, i));
                binding += 1;
            }
            let mut index: Option<u32> = None;
            if pull.index != PullIndex::None {
                index = Some(binding as u32);
                bindings.push(slot(binding, BindingKind::Ibuf, 0));
                binding += 1;
            }
            pull_bindings = Some(PullBindings { pull: pb as u32, slots, index, cache: None });
        }
    }
    let mut capture: Option<CaptureConfig> = None;
    if st.stage == ShaderStage::Vertex {
        if let Some(cap) = &opts.capture {
            let mut bs: Vec<u32> = vec![0; cap.strides.len()];
            // Aliased buffers (the same GL buffer, or not captured into) share the binding of another (possibly later) one.
            let al = |b: usize| cap.alias.as_ref().and_then(|a| a.get(b)).copied().unwrap_or(b as u32) as usize;
            for b in 0..cap.strides.len() {
                if al(b) != b {
                    continue;
                }
                bs[b] = binding as u32;
                bindings.push(bs_writable(binding, BindingKind::Xfb, b as i64, true));
                binding += 1;
            }
            for b in 0..cap.strides.len() {
                bs[b] = bs.get(al(b)).copied().unwrap_or(0);
            }
            let mut c = cap.clone();
            c.bindings = Some(bs);
            capture = Some(c);
        }
    }
    let mut gs_entry = String::new();
    if st.stage == ShaderStage::Geometry {
        let gs = opts.gs.as_ref().ok_or_else(|| LinkError::new("internal: geometry module without options"))?;
        let bb = super::geometry::GsBindings { params: binding, cache: binding + 1, out: binding + 2, idx: binding + 3 };
        bindings.push(slot(binding, BindingKind::Gsparams, 0));
        bindings.push(slot(binding + 1, BindingKind::Gscache, 0));
        bindings.push(bs_writable(binding + 2, BindingKind::Gsout, 0, true));
        bindings.push(bs_writable(binding + 3, BindingKind::Gsidx, 0, true));
        binding += 4;
        gs_entry = geometry_entry(st, gs, &bb, g)?;
    }
    let mut tess_entry = String::new();
    if st.stage == ShaderStage::TessControl {
        let tcs = opts.tcs.as_ref().ok_or_else(|| LinkError::new("internal: tess control module without options"))?;
        let bb = TcsBindings { params: binding as u32, cache: binding as u32 + 1, cp: binding as u32 + 2, patch: binding as u32 + 3, args: binding as u32 + 4 };
        bindings.push(slot(binding, BindingKind::Tsparams, 0));
        bindings.push(slot(binding + 1, BindingKind::Tscache, 0));
        bindings.push(bs_writable(binding + 2, BindingKind::Tscp, 0, true));
        bindings.push(bs_writable(binding + 3, BindingKind::Tspatch, 0, true));
        bindings.push(bs_writable(binding + 4, BindingKind::Tsargs, 0, true));
        binding += 5;
        tess_entry = tcs_entry(st, tcs, &bb, g as u32, &super::vertex::pulling_leaves)?;
    } else if st.stage == ShaderStage::TessEvaluation {
        let tes = opts.tes.as_ref().ok_or_else(|| LinkError::new("internal: tess evaluation module without options"))?;
        let params = binding;
        bindings.push(slot(binding, BindingKind::Tsparams, 0));
        binding += 1;
        let cp = binding;
        bindings.push(slot(binding, BindingKind::Tscp, 0));
        binding += 1;
        let mut patch: Option<i64> = None;
        if tes.patch.is_some() {
            patch = Some(binding);
            bindings.push(slot(binding, BindingKind::Tspatch, 0));
            binding += 1;
        }
        let mut out_binding: Option<i64> = None;
        if tes.capture.is_some() {
            out_binding = Some(binding);
            bindings.push(bs_writable(binding, BindingKind::Tsout, 0, true));
            binding += 1;
        }
        let mut pre: Option<i64> = None;
        let mut xfb_bindings: Vec<u32> = Vec::new();
        if let Some(xfb) = &tes.xfb {
            pre = Some(binding);
            bindings.push(slot(binding, BindingKind::Tspre, 0));
            binding += 1;
            xfb_bindings = vec![0; xfb.strides.len()];
            let al = |k: usize| xfb.alias.as_ref().and_then(|a| a.get(k)).copied().unwrap_or(k as u32) as usize;
            for k in 0..xfb.strides.len() {
                if al(k) != k {
                    continue;
                }
                xfb_bindings[k] = binding as u32;
                bindings.push(bs_writable(binding, BindingKind::Xfb, k as i64, true));
                binding += 1;
            }
            for k in 0..xfb.strides.len() {
                xfb_bindings[k] = xfb_bindings.get(al(k)).copied().unwrap_or(0);
            }
        }
        let outputs = if tes.capture.is_some() || tes.xfb.is_some() { Vec::new() } else { vertex_outputs(st, opts.varyings.as_ref().unwrap_or(&layout.varyings))? };
        let tes_outputs: Vec<TesOutput> =
            outputs.iter().map(|o| TesOutput { field: o.field.clone(), loc: o.loc as u32, ty: o.ty.clone(), interp: o.interp.clone(), acc: o.acc.clone() }).collect();
        let mut eo = tes.entry_options(tes_outputs, stage_epilogue(st));
        eo.extras = opts.extras.clone();
        eo.clip_distances = opts.clip_distances_builtin;
        tess_entry = tes_vertex_entry(
            st,
            &eo,
            &TesBindings { params: params as u32, cp: cp as u32, patch: patch.map(|p| p as u32), out: out_binding.map(|p| p as u32), pre: pre.map(|p| p as u32), xfb: Some(xfb_bindings) },
            g as u32,
            &super::vertex::pulling_leaves,
        )?;
    }
    if st.stage == ShaderStage::Fragment && opts.fsr.as_ref().is_some_and(|f| f.attachment.is_some()) {
        lines.push(format!("@group({g}) @binding({binding}) var _wsrt: texture_2d_array<u32>;"));
        bindings.push(slot(binding, BindingKind::Fsrimg, 0));
        binding += 1;
    }
    // 64-bit storage atomics (NV_shader_atomic_int64): spin locks in a zeroed storage buffer shared by all draws.
    if st.enables.contains("_lock64") {
        lines.push(format!("@group({g}) @binding({binding}) var<storage, read_write> _w_lock64g: array<atomic<u32>, {LOCK64_COUNT}>;"));
        bindings.push(bs_writable(binding, BindingKind::Lock64, 0, true));
        binding += 1;
    }
    if st.stage == ShaderStage::Fragment && opts.count_invocations {
        lines.push(format!("@group({g}) @binding({binding}) var<storage, read_write> _wfsinv: atomic<u32>;"));
        bindings.push(bs_writable(binding, BindingKind::Fsstat, 0, true));
        binding += 1;
    }
    if st.stage == ShaderStage::Fragment && spilled_varyings(opts.varyings.as_ref().unwrap_or(&layout.varyings)).is_some() {
        lines.push(format!("@group({g}) @binding({binding}) var<storage, read> _wsbuf: array<u32>;"));
        bindings.push(slot(binding, BindingKind::Spill, 0));
        binding += 1;
    }
    if st.stage == ShaderStage::Fragment {
        if let Some(et) = &opts.early_tests {
            if et.depth.as_ref().is_some_and(|d| !d.is_empty()) {
                lines.push(format!("@group({g}) @binding({binding}) var _w_edepth: texture_depth_2d;"));
                bindings.push(slot(binding, BindingKind::Earlydepth, 0));
                binding += 1;
            }
            if et.stencil.is_some() {
                lines.push(format!("@group({g}) @binding({binding}) var _w_estencil: texture_2d<u32>;"));
                bindings.push(slot(binding, BindingKind::Earlystencil, 0));
                binding += 1;
            }
            if let Some(mk0) = &et.marker {
                let t = if mk0.emu.is_some() { "texture_2d_array<f32>" } else if mk0.samples > 1 { "texture_multisampled_2d<f32>" } else { "texture_2d<f32>" };
                lines.push(format!("@group({g}) @binding({binding}) var _w_emark: {t};"));
                bindings.push(slot(binding, BindingKind::Earlymarker, 0));
                binding += 1;
            }
        }
        if let Some(f) = &opts.fb_fetch {
            let tex = |t: &str, samples: i64, layered: bool| {
                if samples > 1 { format!("texture_multisampled_2d<{t}>") } else if layered { format!("texture_2d_array<{t}>") } else { format!("texture_2d<{t}>") }
            };
            for (loc, c) in &f.colors {
                let t = match c.kind {
                    InputKind::Sint => "i32",
                    InputKind::Uint => "u32",
                    InputKind::Float => "f32",
                };
                lines.push(format!("@group({g}) @binding({binding}) var _w_fbf{loc}: {};", tex(t, c.samples, c.layered)));
                bindings.push(slot(binding, BindingKind::Fbfetch, *loc));
                binding += 1;
            }
            if let Some(d) = f.depth.filter(|d| *d != 0) {
                lines.push(format!("@group({g}) @binding({binding}) var _w_fbfd: {};", tex("f32", d, f.layered)));
                bindings.push(slot(binding, BindingKind::Fbfetch, 8));
                binding += 1;
            }
            if let Some(s) = f.stencil.filter(|s| *s != 0) {
                lines.push(format!("@group({g}) @binding({binding}) var _w_fbfs: {};", tex("u32", s, f.layered)));
                bindings.push(slot(binding, BindingKind::Fbfetch, 9));
                binding += 1;
            }
        }
    }
    let _ = binding;
    if st.stage == ShaderStage::Fragment {
        // interpolateAt*: offset from the point the inputs were interpolated at to the pixel center
        // (emulated multisampling evaluates them at a sample position).
        let e = opts.ms_emu_sample;
        let ofs: [f64; 2] = match e {
            Some(e) => {
                let p = e.position(e.index);
                [0.5 - p.0, 0.5 - p.1]
            }
            None => [0.0, 0.0],
        };
        // _W_CENTER: offset from the pass's sample position to the pixel center. _W_IPOFS: from where plain inputs
        // were evaluated (the sample position when the shader runs per sample, else the center) to the center.
        let per_sample = e.is_some_and(|e| e.per_sample || st.builtin_inputs.contains("gl_SampleID") || st.builtin_inputs.contains("gl_SamplePosition"));
        lines.push(format!("const _W_CENTER = vec2<f32>({}f, {}f);", jsnum::fmt(ofs[0]), jsnum::fmt(ofs[1])));
        lines.push(format!(
            "const _W_IPOFS = vec2<f32>({}f, {}f);",
            if per_sample { jsnum::fmt(ofs[0]) } else { "0".to_string() },
            if per_sample { jsnum::fmt(ofs[1]) } else { "0".to_string() }
        ));
        // Offset of sample i of an n-sample pixel from its center (interpolateAtSample).
        if st.body.contains("_w_sofs(") {
            lines.push(sample_offset_function_wgsl_for(opts.ms_emu_sample));
        }
        if opts.line_smooth || opts.polygon_smooth || opts.conservative {
            lines.push(CLIP_AREA_WGSL.to_string());
        }
        // Offset from the pixel center to the centroid (interpolateAtCentroid / centroid inputs).
        lines.push("var<private> _wcofs: vec2<f32>;".to_string());
    }
    // (The entry points see the records option only when the block is an array of records.)
    let unrecorded;
    let eopts = if opts.draw_records.is_some() && draw_records == 0 {
        unrecorded = ModuleOptions { draw_records: None, ..opts.clone() };
        &unrecorded
    } else {
        opts
    };
    let mut virt = None;
    let mut shared_buffer = false;
    let entry = match st.stage {
        ShaderStage::TessControl | ShaderStage::TessEvaluation => tess_entry,
        ShaderStage::Geometry => gs_entry,
        ShaderStage::Vertex => match &capture {
            Some(c) => {
                let mut o2 = eopts.clone();
                o2.capture = Some(c.clone());
                vertex_entry(layout, st, &o2, pull_bindings.as_ref())?
            }
            None => vertex_entry(layout, st, eopts, pull_bindings.as_ref())?,
        },
        ShaderStage::Fragment => fragment_entry(layout, st, eopts)?,
        ShaderStage::Compute => {
            let size = opts.workgroup_size.unwrap_or(st.workgroup_size);
            virt = opts.compute_limits.and_then(|(dims, invocations, _)| crate::linker::types::virtual_workgroup(size, dims, invocations));
            shared_buffer = virt.is_some() || opts.compute_limits.is_some_and(|(.., storage)| i64::from(st.shared_bytes) > storage);
            compute_entry(st, opts.workgroup_size, virt, shared_buffer)?
        }
    };
    // Resolve sampler-state placeholders emitted by the translator.
    let mut body = st.body.clone();
    for (from, to) in &pool_atomics {
        body = body.replace(from.as_str(), to);
    }
    // Shadow lookups with or without their comparison by hand (a sampler with a LOD bias; see `select_shadow_bias`).
    if body.contains(SHADOW_BIAS_MARKER_END) {
        let biased = |tex: &str| {
            layout.samplers.iter().enumerate().any(|(i, s)| contains(&opts.shadow_bias, i as i64) && s.vars.iter().any(|v| v.stage == st.stage && v.tex_var == tex))
        };
        body = select_shadow_bias(&body, biased);
    }
    // Storage blocks sharing another block's binding (ssboAliases): its variable stands for them.
    for (&j, &i) in &ssbo_alias {
        if let (Some(vj), Some(vi)) = (ssbo_var(j), ssbo_var(i)) {
            match ssbo_bitcast.get(&j) {
                Some((a, c)) => {
                    if let Some(b) = bitcast_alias_rewrite(&body, &vj.wgsl_var, a, &vi.wgsl_var, c) {
                        body = b;
                    }
                }
                None => body = replace_word(&body, &vj.wgsl_var, &vi.wgsl_var),
            }
        }
    }
    // Buffer-backed images sharing another one's buffer (imageBufAliases): its buffer stands for theirs in the atomics
    // the translated code inlines.
    for (&j, &i) in opts.image_buf_aliases.iter().flatten() {
        let from = layout.images.get(j as usize).and_then(|im| im.vars.iter().find(|v| v.stage == st.stage)).map(|v| v.wgsl_var.clone());
        let to = layout.images.get(i as usize).and_then(|im| im.vars.iter().find(|v| v.stage == st.stage)).map(|v| v.wgsl_var.clone());
        if let (Some(from), Some(to)) = (from, to) {
            body = body.replace(&format!("&{from}["), &format!("&{to}["));
        }
    }
    // Images sharing another image's binding (imageAliases): its variable stands for them.
    for (&j, &i) in opts.image_aliases.iter().flatten() {
        let from = layout.images.get(j as usize).and_then(|im| im.vars.iter().find(|v| v.stage == st.stage)).map(|v| v.wgsl_var.clone());
        let to = layout.images.get(i as usize).and_then(|im| im.vars.iter().find(|v| v.stage == st.stage)).map(|v| v.wgsl_var.clone());
        if let (Some(from), Some(to)) = (from, to) {
            body = replace_word(&body, &from, &to);
        }
    }
    // (The markers are only there when the body samples or loads through a texture: a body without one is left alone.)
    if body.contains("0u/*@smp:") {
        static RE_SMP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"0u/\*@smp:([A-Za-z0-9_]+)\*/").unwrap());
        body = RE_SMP
            .replace_all(&body, |c: &Captures| {
                let tex = &c[1];
                let idx = layout.samplers.iter().position(|s| s.vars.iter().any(|v| v.stage == st.stage && v.tex_var == tex));
                format!("{}u", idx.unwrap_or(0))
            })
            .into_owned();
    }
    if body.contains("0u/*@img:") {
        static RE_IMG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"0u/\*@img:([A-Za-z0-9_]+)\*/").unwrap());
        body = RE_IMG
            .replace_all(&body, |c: &Captures| {
                let v = &c[1];
                let idx = layout.images.iter().position(|im| im.vars.iter().any(|x| x.stage == st.stage && x.wgsl_var == v));
                format!("{}u", idx.unwrap_or(0))
            })
            .into_owned();
    }
    // Packed atomic counter buffers: every counter array is the shared binding (each _wacb_* is its region).
    if !packed_atomics.is_empty() {
        let alt: Vec<String> = packed_atomics.iter().map(|n| regex::escape(n)).collect();
        if let Some(re) = super::stage_module_helpers::build_regex(&format!(r"\b(?:{})\b", alt.join("|"))) {
            body = re.replace_all(&body, "_wacpack").into_owned();
        }
    }
    // Atomic counter buffers sharing a binding: its variable indexed with their own word bias (_wacb_*).
    for (from, to) in &atomic_renames {
        body = replace_word(&body, from, to);
    }
    let pre = lines
        .iter()
        .cloned()
        .chain([COMMON_WGSL.to_string(), default_struct, st.layout_emitter.borrow().definitions()])
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    body = hoist_fp64_calls(&body, &format!("{pre}\n{body}"));
    let mut code = [pre, body, entry].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n");
    for (var, ls, kind, arrayed, cube) in &large_vars {
        code = super::large_sampler::rewrite(&code, var, ls, *kind, *arrayed, st.stage == ShaderStage::Fragment, *cube)?;
    }
    if st.builtin_inputs.contains("gl_SubGroupInvocationARB") {
        code = subgroup_entries(&code);
    }
    if draw_records > 0 {
        // Every access of the block reads the draw's record (`_wrec`, set first thing by the entry point).
        static RE_U: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\b_u\b").unwrap());
        code = RE_U.replace_all(&code, "_ua[_wrec]").into_owned();
    }
    if let Some(at) = pool_binding {
        pool_blocks(&mut code, g, at, &pooled_blocks, can_write)?;
    }
    if shared_buffer {
        let invocations = opts.workgroup_size.unwrap_or(st.workgroup_size).iter().product::<i64>();
        let groups = virt.map(|v: ([i64; 3], [i64; 3])| v.1.iter().product::<i64>());
        let bytes = shared_to_buffer(&mut code, g, binding, groups)?;
        let _ = invocations;
        bindings.push(BindingSlot { index: bytes as i64, ..bs_writable(binding, BindingKind::Sharedmem, 0, true) });
        if virt.is_some() {
            code.push_str(&format!("@group({g}) @binding({}) var<storage, read> _wvo: array<vec4<u32>, 2>;\n", binding + 1));
            bindings.push(slot(binding + 1, BindingKind::Virtualbase, 0));
        }
    }
    // (A fragment stage that reads no default block agrees with any records of the vertex stage.)
    let reported = if draw_records == 0 && st.stage == ShaderStage::Fragment && !need_default { opts.draw_records.map_or(0, |r| r.count) } else { draw_records };
    Ok(StageModule { stage: st.stage, code, entry_point: "main".to_string(), bindings, draw_records: reported, reads_default: need_default })
}

/// The size and alignment of a WGSL type of a storage block; the structures it names are in `code`.
fn wgsl_layout(ty: &str, code: &str) -> Option<(u64, u64)> {
    let ty = ty.trim();
    if let Some(inner) = ty.strip_prefix("atomic<").and_then(|x| x.strip_suffix('>')) {
        return wgsl_layout(inner, code);
    }
    if matches!(ty, "f32" | "u32" | "i32") {
        return Some((4, 4));
    }
    if ty == "f16" {
        return Some((2, 2));
    }
    let bytes = |x: &str| if x.contains("f16") { 2u64 } else { 4 };
    for (n, name) in [(2u64, "vec2"), (3, "vec3"), (4, "vec4")] {
        if ty.starts_with(name) {
            let b = bytes(ty);
            return Some((n * b, if n == 3 { 4 * b } else { n * b }));
        }
    }
    if let Some(rest) = ty.strip_prefix("mat") {
        let (c, r): (u64, u64) = (rest[..1].parse().ok()?, rest[2..3].parse().ok()?);
        let b = bytes(ty);
        let align = if r == 3 { 4 * b } else { r * b };
        return Some((c * align, align));
    }
    if let Some(inner) = ty.strip_prefix("array<").and_then(|x| x.strip_suffix('>')) {
        let (of, count) = split_array(inner);
        let (size, align) = wgsl_layout(of, code)?;
        let stride = size.next_multiple_of(align);
        return Some((stride * count.unwrap_or(1), align));
    }
    let (start, end) = struct_span(ty, code)?;
    let (mut at, mut most) = (0u64, 1u64);
    for member in split_members(&code[start..end]) {
        let (attrs, of) = member.rsplit_once(':')?;
        let attr = |name: &str| attrs.split(&format!("@{name}(")).nth(1).and_then(|x| x.split(')').next()).and_then(|x| x.trim().parse::<u64>().ok());
        let (size, natural) = wgsl_layout(of, code)?;
        let align = attr("align").unwrap_or(natural);
        at = at.next_multiple_of(align);
        at += attr("size").unwrap_or(size);
        most = most.max(align);
    }
    Some((at.next_multiple_of(most), most))
}

/// The element type and the count of the inside of `array<...>`.
fn split_array(inner: &str) -> (&str, Option<u64>) {
    let mut depth = 0;
    for (i, c) in inner.char_indices().rev() {
        match c {
            '>' => depth += 1,
            '<' => depth -= 1,
            ',' if depth == 0 => return (&inner[..i], inner[i + 1..].trim().trim_end_matches('u').parse().ok()),
            _ => {}
        }
    }
    (inner, None)
}

/// Where the members of the structure `name` are in `code`.
fn struct_span(name: &str, code: &str) -> Option<(usize, usize)> {
    let at = code.find(&format!("struct {name} {{"))?;
    let start = at + name.len() + 9;
    let end = start + code[start..].find('}')?;
    Some((start, end))
}

fn split_members(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let (mut depth, mut from) = (0, 0);
    for (i, c) in body.char_indices() {
        match c {
            '<' | '(' => depth += 1,
            '>' | ')' => depth -= 1,
            ',' if depth == 0 => {
                out.push(body[from..i].trim().to_string());
                from = i + 1;
            }
            _ => {}
        }
    }
    let last = body[from..].trim();
    if !last.is_empty() {
        out.push(last.to_string());
    }
    out.retain(|m| !m.is_empty());
    out
}

/// Makes the storage blocks of [`ModuleOptions::block_pool`] members of one binding: their runtime arrays get the length of the bound range, and what
/// the code reads of a block goes through the member.
fn pool_blocks(code: &mut String, g: i64, binding: i64, blocks: &[(String, String, u64, u64)], writable: bool) -> Result<()> {
    let mut members = String::new();
    for (k, (var, name, bytes, at)) in blocks.iter().enumerate() {
        let (start, end) = struct_span(name, code).ok_or_else(|| LinkError::new("a pooled storage block has no structure"))?;
        let parts = split_members(&code[start..end]);
        let mut count = None;
        let mut fixed_end = 0u64;
        let mut rewritten = Vec::with_capacity(parts.len());
        for m in &parts {
            let Some((attrs, of)) = m.rsplit_once(':') else { rewritten.push(m.clone()); continue };
            let of = of.trim();
            let runtime = of.strip_prefix("array<").and_then(|x| x.strip_suffix('>')).filter(|inner| split_array(inner).1.is_none());
            let (size, align) = wgsl_layout(of, code).ok_or_else(|| LinkError::new("a pooled storage block has a type of unknown size"))?;
            let attr = |n: &str| attrs.split(&format!("@{n}(")).nth(1).and_then(|x| x.split(')').next()).and_then(|x| x.trim().parse::<u64>().ok());
            let start_at = fixed_end.next_multiple_of(attr("align").unwrap_or(align));
            if let Some(inner) = runtime {
                let stride = size.next_multiple_of(align);
                let n = bytes.saturating_sub(start_at) / stride;
                count = Some((attrs.trim().rsplit(' ').next().unwrap_or("").to_string(), n));
                rewritten.push(format!("{attrs}: array<{inner}, {}>", n.max(1)));
            } else {
                rewritten.push(m.clone());
            }
            fixed_end = start_at + attr("size").unwrap_or(size);
        }
        // (A structure of its own: blocks of an array of blocks share theirs, and are not all members.)
        let own = format!("{name}_wp{k}");
        code.push_str(&format!("\nstruct {own} {{ {} }}\n", rewritten.join(", ")));
        // (The lengths of its arrays are the bound range's, also when that holds none.)
        let member = format!("_wbp.m{k}");
        if let Some((_, n)) = count {
            let re = Regex::new(&format!(r"arrayLength\(&{}(\.[A-Za-z0-9_]+)*\)", regex::escape(var))).map_err(|e| LinkError::new(&e.to_string()))?;
            *code = re.replace_all(code, format!("{n}u").as_str()).into_owned();
        }
        let re = Regex::new(&format!(r"\b{}\b", regex::escape(var))).map_err(|e| LinkError::new(&e.to_string()))?;
        *code = re.replace_all(code, member.as_str()).into_owned();
        let (size, _) = wgsl_layout(&own, code).ok_or_else(|| LinkError::new("a pooled storage block has a type of unknown size"))?;
        let next = blocks.get(k + 1).map_or(at + (*bytes).max(size), |b| b.3);
        members.push_str(&format!(" @align(256) @size({}) m{k}: {own},", next - at));
    }
    code.push_str(&format!("\nstruct _WBlockPool {{{members} }}\n@group({g}) @binding({binding}) var<storage, {}> _wbp: _WBlockPool;\n", if writable { "read_write" } else { "read" }));
    Ok(())
}

/// Moves what a compute shader shares in a workgroup to a storage buffer with a part for each workgroup (`_wgi`, set by the entry point): for more than the
/// device's workgroup storage, or for a workgroup that is several of the device's, whose invocations a barrier holds by a counter in the part
/// (`rendezvous`: the invocations of the workgroup). The bytes of a part.
fn shared_to_buffer(code: &mut String, g: i64, binding: i64, rendezvous: Option<i64>) -> Result<u64> {
    let re = Regex::new(r"var<workgroup>\s+(\w+)\s*:\s*([^;]+);").map_err(|e| LinkError::new(e.to_string()))?;
    let vars: Vec<(String, String)> = re.captures_iter(code).map(|c| (c[1].to_string(), c[2].trim().to_string())).collect();
    *code = re.replace_all(code, "").into_owned();
    for (name, _) in &vars {
        let word = Regex::new(&format!(r"\b{}\b", regex::escape(name))).map_err(|e| LinkError::new(e.to_string()))?;
        *code = word.replace_all(code, format!("_wgp[_wgi % arrayLength(&_wgp)].{name}").as_str()).into_owned();
    }
    *code = code.replace("ptr<workgroup,", "ptr<storage,");
    let barrier = match rendezvous {
        Some(_) => "_w_vbar();",
        None => "storageBarrier(); workgroupBarrier();",
    };
    *code = code.replace("workgroupBarrier();", barrier);
    let members: String = vars.iter().map(|(n, t)| format!(" {n}: {t},")).collect();
    code.push_str(&format!(
        "\nstruct _WShared {{ _w_bc: atomic<u32>, _w_bg: atomic<u32>,{members} }}\n@group({g}) @binding({binding}) var<storage, read_write> _wgp: array<_WShared>;\nvar<private> _wgi: u32;\n"
    ));
    if let Some(groups) = rendezvous {
        // A barrier of a workgroup that is `groups` of the device's: every invocation stops at the barrier of the device's workgroup, its first invocation counts
        // the arrival of that workgroup, and all of them go on when the first has seen all of the workgroups arrive, a value that reaches them through
        // `workgroupUniformLoad`: their control flow stays uniform, and the barriers of the memory are legal after it. (This relies on the device running the
        // workgroups of a dispatch side by side: past a bound the workgroup goes on without the others.)
        code.push_str(&format!(
            "var<workgroup> _wl: u32;\nvar<private> _wrli: u32;\nvar<private> _wbn: u32;\nfn _w_vbar() {{\n  storageBarrier();\n  workgroupBarrier();\n  let i = _wgi % arrayLength(&_wgp);\n  _wbn = _wbn + 1u;\n  let goal = _wbn * {groups}u;\n  if (_wrli == 0u) {{ _ = atomicAdd(&_wgp[i]._w_bc, 1u); }}\n  var spin = 0u;\n  loop {{\n    if (_wrli == 0u) {{ _wl = select(0u, 1u, atomicLoad(&_wgp[i]._w_bc) >= goal); }}\n    if (workgroupUniformLoad(&_wl) != 0u || spin > 4194304u) {{ break; }}\n    spin = spin + 1u;\n  }}\n  storageBarrier();\n  workgroupBarrier();\n}}\n"
        ));
    }
    wgsl_layout("_WShared", code).map(|l| l.0).ok_or_else(|| LinkError::new("a shared variable has a type of unknown size"))
}
