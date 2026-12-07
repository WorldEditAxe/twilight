//! Program linking: linkProgram (reflection, binding assignment, interface checks). Ports
//! `src/glsl/linker/link-program.ts`; the default uniform initial values, block / atomic counter, attribute /
//! fragment output and stage interface sections live in `link_program_*.rs` (same order as the TS function).
//!
//! `linkProgram(stages0, opts = {})` is `link_program(&stages0, &opts)` (`opts` = `&LinkOptions::default()` for `{}`).
use std::collections::BTreeSet;
use std::rc::Rc;

use indexmap::{IndexMap, IndexSet};

use crate::linker::io::{enumerate_leaves, gl_components, gl_type_enum, Leaf, LinkError};
use crate::linker::link_program_blocks::{link_atomic_counters, link_blocks};
use crate::linker::link_program_init::{default_init, js_string};
use crate::linker::link_program_io::{check_stage_interfaces, link_attributes, link_frag_outputs};
use crate::linker::matching::{check_location_aliasing, match_varyings, with_primitive_shading_rate};
use crate::linker::types::*;
use crate::translator::stage_types::InterfaceVarRef;
use crate::translator::{ShaderStage, TranslatedStage};
use crate::types::{
    contains_half, contains_opaque, layout_of, round_up, strip_opaque, type_equals, type_equals_deep, type_name, BlockLayout, GType,
    ScalarKind,
};

/// The part of a GL name before the first `.` or `[` (`name.split(/[.[]/)[0]`, `name.replace(/[.[].*$/, '')`).
pub(crate) fn root_name(name: &str) -> &str {
    match name.find(['.', '[']) {
        Some(i) => &name[..i],
        None => name,
    }
}

/// `/^\[(\d+)\]/.exec(s)` -> the index.
fn leading_index(s: &str) -> Option<i64> {
    let r = s.strip_prefix('[')?;
    let end = r.find(']')?;
    let digits = &r[..end];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(digits.parse().unwrap_or(i64::MAX))
}

fn layout_err(e: crate::CompileError) -> LinkError {
    LinkError::new(e.message)
}

fn set_location(locations: &mut Vec<Option<UniformLocationInfo>>, idx: i64, info: UniformLocationInfo) {
    let i = idx.max(0) as usize;
    if i >= locations.len() {
        locations.resize(i + 1, None);
    }
    locations[i] = Some(info);
}

pub fn link_program(stages0: &StageMap, opts: &LinkOptions) -> Result<ProgramLayout, LinkError> {
    let stages = with_primitive_shading_rate(stages0);
    let vs = stages.get(&ShaderStage::Vertex).cloned();
    let fs = stages.get(&ShaderStage::Fragment).cloned();
    let cs = stages.get(&ShaderStage::Compute).cloned();
    let gs = stages.get(&ShaderStage::Geometry).cloned();
    let tcs = stages.get(&ShaderStage::TessControl).cloned();
    let tes = stages.get(&ShaderStage::TessEvaluation).cloned();
    for st in stages.values() {
        if st.main_fn.is_empty() {
            return Err(LinkError::new(format!("{} shader: missing main() function", st.stage.as_str())));
        }
        if st.stage == ShaderStage::Compute && !st.workgroup_size_declared && st.es_version == 0 {
            return Err(LinkError::new("compute shader: no local work group size declared (layout(local_size_x = ...) in;)"));
        }
        if let Some(lonely) = st.subroutines.as_ref().and_then(|s| s.uniforms.iter().find(|u| u.compatible.is_empty())) {
            return Err(LinkError::new(format!("{} shader: no subroutine function is compatible with subroutine uniform '{}'", st.stage.as_str(), lonely.name)));
        }
        if let Some(f) = st.undefined_functions.as_ref().and_then(|u| u.first()) {
            return Err(LinkError::new(format!("{} shader: function '{}' is called but never defined", st.stage.as_str(), f)));
        }
        if let Some(e) = st.location_limit_error.as_ref().filter(|e| !e.is_empty()) {
            return Err(LinkError::new(e.clone()));
        }
    }
    for st in stages.values() {
        if st.uses_clip_vertex && st.uses_clip_distance {
            return Err(LinkError::new(format!("{} shader: gl_ClipVertex and gl_ClipDistance cannot both be written", st.stage.as_str())));
        }
    }
    let sep = opts.separable;
    if tcs.is_some() && tes.is_none() && !sep {
        return Err(LinkError::new("a tessellation control shader requires a tessellation evaluation shader"));
    }
    if tes.is_some() && vs.is_none() && !sep {
        return Err(LinkError::new("tessellation requires a vertex shader"));
    }
    // OpenGL ES 3.2 section 7.3: a non-separable program with a tessellation evaluation shader has a control shader too.
    if let Some(t) = &tes {
        if tcs.is_none() && !sep && t.es_version != 0 {
            return Err(LinkError::new("a tessellation evaluation shader requires a tessellation control shader"));
        }
        if !t.tess.as_ref().is_some_and(|x| x.domain_declared) {
            return Err(LinkError::new("tessellation evaluation shader must declare a primitive mode (triangles, quads or isolines)"));
        }
    }
    if let Some(t) = &tcs {
        if t.tess.as_ref().map_or(true, |x| x.out_vertices == 0) {
            return Err(LinkError::new("tessellation control shader must declare layout(vertices = N) out"));
        }
    }
    if cs.is_some() && (vs.is_some() || fs.is_some() || gs.is_some() || tcs.is_some() || tes.is_some()) {
        return Err(LinkError::new("a compute shader cannot be linked with other stages"));
    }
    if gs.is_some() && vs.is_none() && !sep {
        return Err(LinkError::new("a geometry shader requires a vertex shader"));
    }
    // OpenGL ES 3.2 section 7.3: a compute shader declares its local work group size.
    if let Some(c) = &cs {
        if c.es_version != 0 && !c.workgroup_size_declared {
            return Err(LinkError::new("the compute shader does not declare its local work group size"));
        }
    }
    if let Some(g) = &gs {
        let gi = g.geometry.as_ref();
        if gi.map_or(true, |x| x.max_vertices == 0 && !x.max_vertices_declared) {
            return Err(LinkError::new("geometry shader must declare layout(max_vertices = N) out"));
        }
        if gi.map_or(true, |x| !x.input_declared || !x.output_declared) {
            return Err(LinkError::new("geometry shader must declare its input and output primitive types"));
        }
    }
    if cs.is_none() && vs.is_none() && fs.is_none() && !(sep && (gs.is_some() || tcs.is_some() || tes.is_some())) && !(opts.allow_empty && gs.is_none() && tcs.is_none() && tes.is_none()) {
        return Err(LinkError::new("no shaders attached"));
    }
    // Explicit interface locations may not overlap within a stage's inputs or outputs (fragment outputs
    // per index; tessellation per-vertex/patch spaces are separate). With layout(component), variables may share a
    // location when their components do not overlap and they have the same numerical type, width and interpolation
    // (GLSL 4.60 section 4.4.1). Vertex inputs are checked with the attributes (they may alias).
    for st in [&vs, &tcs, &tes, &gs, &fs].into_iter().flatten() {
        let (inputs, outputs): (&Vec<InterfaceVarRef>, &Vec<InterfaceVarRef>) = match &st.io_reflect {
            Some(io) => (&io.inputs, &io.outputs),
            None => (&st.inputs, &st.outputs),
        };
        let no_inputs = Vec::new();
        check_location_aliasing(outputs, st.stage != ShaderStage::Fragment)?;
        check_location_aliasing(if st.stage == ShaderStage::Vertex { &no_inputs } else { inputs }, true)?;
    }
    let list: Vec<Rc<TranslatedStage>> = [&vs, &tcs, &tes, &gs, &fs, &cs].into_iter().flatten().cloned().collect();
    // GLSL 4.60 section 7.1.1: gl_PerVertex redeclared on both sides of a stage interface must match.
    let chain_stages: Vec<Rc<TranslatedStage>> = [&vs, &tcs, &tes, &gs].into_iter().flatten().cloned().collect();
    for i in 0..chain_stages.len().saturating_sub(1) {
        let out = &chain_stages[i].per_vertex_out;
        let inp = &chain_stages[i + 1].per_vertex_in;
        if let (Some(o), Some(n)) = (out, inp) {
            if o.join(",") != n.join(",") {
                return Err(LinkError::new(format!(
                    "the gl_PerVertex redeclarations of the {} and {} shaders do not match",
                    chain_stages[i].stage.as_str(),
                    chain_stages[i + 1].stage.as_str()
                )));
            }
        }
    }
    // GLSL 4.10 section 7.1: a redeclared gl_PerVertex block meets a redeclared one in the next stage when that stage
    // uses it (an implicit block is a different block, as in Mesa; piglit interstage-pervertex-redeclaration-needed).
    for i in 0..chain_stages.len().saturating_sub(1) {
        let prod = &chain_stages[i];
        let cons = &chain_stages[i + 1];
        if prod.es_version != 0 || cons.es_version != 0 || prod.version < 150 || cons.version < 150 {
            continue;
        }
        let cons_uses = cons.builtin_inputs.contains("gl_in");
        let prod_writes = ["gl_Position", "gl_PointSize", "gl_ClipDistance", "gl_CullDistance", "gl_out"].iter().any(|n| prod.builtin_outputs.contains(*n));
        if cons_uses && prod_writes && prod.per_vertex_out.is_some() != cons.per_vertex_in.is_some() {
            let (a, b) = if prod.per_vertex_out.is_some() { (prod.stage, cons.stage) } else { (cons.stage, prod.stage) };
            return Err(LinkError::new(format!(
                "the gl_PerVertex block is redeclared by the {} shader but not by the {} shader that uses it",
                a.as_str(),
                b.as_str()
            )));
        }
    }
    // GL 4.6 section 7.4.1 (ARB_separate_shader_objects): separable programs must redeclare the gl_PerVertex
    // blocks they use. As in Mesa, this is enforced where two stages of the same separable program meet: a
    // stage reading gl_in[] through the implicit block, fed by a stage of the program that did not redeclare
    // its output block, fails to link (GLSL 1.50+; single-stage programs and older shaders are not affected).
    if opts.per_vertex_redeclaration {
        for i in 0..chain_stages.len().saturating_sub(1) {
            let prod = &chain_stages[i];
            let cons = &chain_stages[i + 1];
            if cons.es_version != 0 || cons.version < 150 {
                continue;
            }
            if cons.builtin_inputs.contains("gl_in") && cons.per_vertex_in.is_none() && prod.per_vertex_out.is_none() {
                return Err(LinkError::new(format!("{} shader: gl_in of a separable program requires the gl_PerVertex blocks to be redeclared", cons.stage.as_str())));
            }
        }
    }
    // GL 4.6 section 7.10: subroutine indices below GL_MAX_SUBROUTINES (256), subroutine uniform locations below
    // GL_MAX_SUBROUTINE_UNIFORM_LOCATIONS (1024).
    for st in &list {
        let Some(info) = &st.subroutines else { continue };
        for f in &info.functions {
            if f.index >= 256 {
                return Err(LinkError::new(format!("subroutine '{}' has index {} (GL_MAX_SUBROUTINES is 256)", f.name, f.index)));
            }
        }
        if info.num_locations > 1024 {
            return Err(LinkError::new(format!(
                "the {} shader needs {} subroutine uniform locations (GL_MAX_SUBROUTINE_UNIFORM_LOCATIONS is 1024)",
                st.stage.as_str(),
                info.num_locations
            )));
        }
    }
    // GLSL 1.30 section 4.3.7: gl_Color / gl_FrontColor / gl_BackColor (and the secondary colors) that are
    // statically used must all have the same interpolation qualifier ('default' differs from 'smooth').
    for family in [["gl_FrontColor", "gl_BackColor"], ["gl_FrontSecondaryColor", "gl_BackSecondaryColor"]] {
        let mut quals: IndexSet<String> = IndexSet::new();
        let outs = vs.iter().flat_map(|s| s.outputs.iter());
        let ins = fs.iter().flat_map(|s| s.inputs.iter());
        for v in outs.chain(ins) {
            let v = v.borrow();
            if v.legacy_color && family.contains(&v.name.as_str()) {
                quals.insert(v.legacy_qualifier.clone().unwrap_or_else(|| "default".into()));
            }
        }
        if quals.len() > 1 {
            return Err(LinkError::new(format!("{} and the matching fragment input are declared with different interpolation qualifiers", family.join(" / "))));
        }
    }
    // GLSL 1.10-1.30: the vertex shader must write gl_Position (Mesa: a link error before GLSL 1.40).
    // (The program's GLSL version is the highest of its shaders, as Mesa's.)
    let prog_version = stages.values().map(|x| x.version).max().unwrap_or(i32::MIN);
    if let Some(v) = &vs {
        if v.es_version == 0 && prog_version < 140 && !v.builtin_outputs.contains("gl_Position") && !sep {
            return Err(LinkError::new("the vertex shader does not write gl_Position"));
        }
    }
    // ARB_gpu_shader5: vertex streams other than 0 need point output; only stream 0 reaches the fragment shader.
    if let Some(g) = &gs {
        let gi = g.geometry.as_ref();
        let streams = gi.and_then(|x| x.streams).unwrap_or(1);
        if (streams > 1 || g.outputs.iter().any(|o| o.borrow().stream.unwrap_or(0) > 0)) && gi.map(|x| x.output) != Some(crate::translator::stage_types::GsOutput::Points) {
            return Err(LinkError::new("a geometry shader emitting to vertex streams other than 0 must output points"));
        }
    }
    // OpenGL ES: all shaders of a program use the same shading language version (ESSL 3.00 section 1.5).
    let es_versions: IndexSet<i32> = list.iter().map(|st| st.es_version).collect();
    if es_versions.len() > 1 && es_versions.iter().any(|v| *v != 0) {
        return Err(LinkError::new("shaders of different shading language versions cannot be linked"));
    }

    // -- default uniforms (union, in declaration order)
    let mut members: Vec<DefaultMember> = Vec::new();
    let mut by_name: IndexMap<String, usize> = IndexMap::new();
    for st in &list {
        for ur in &st.default_uniforms {
            let u = ur.borrow();
            if let Some(&pi) = by_name.get(&u.name) {
                let prev = &mut members[pi].decl;
                if !type_equals(&prev.ty, &u.ty) || type_name(&prev.ty) != type_name(&u.ty) || (st.es_version != 0 && !type_equals_deep(&prev.ty, &u.ty)) {
                    return Err(LinkError::new(format!("uniform '{}' has different types in different stages", u.name)));
                }
                if st.es_version != 0 {
                    if let (Some(a), Some(b)) = (&prev.precision, &u.precision) {
                        if !a.is_empty() && !b.is_empty() && a != b {
                            return Err(LinkError::new(format!("uniform '{}' has different precisions in different stages", u.name)));
                        }
                    }
                }
                if let (Some(a), Some(b)) = (prev.location, u.location) {
                    if a != b {
                        return Err(LinkError::new(format!("uniform '{}' has different explicit locations in different stages", u.name)));
                    }
                }
                if prev.location.is_none() && u.location.is_some() {
                    prev.location = u.location;
                }
                // An initializer in any stage initializes the program's uniform; all initializers must agree (GLSL 4.60 section 4.3.5).
                if let (Some(ui), Some(pi)) = (&u.init, &prev.init) {
                    if ui.v.iter().map(js_string).collect::<Vec<_>>().join(",") != pi.v.iter().map(js_string).collect::<Vec<_>>().join(",") {
                        return Err(LinkError::new(format!("uniform '{}' has different initializers in different stages", u.name)));
                    }
                }
                if u.init.is_some() && prev.init.is_none() {
                    prev.init = u.init.clone();
                }
                continue;
            }
            by_name.insert(u.name.clone(), members.len());
            members.push(DefaultMember { decl: u.clone(), offset: 0 });
        }
    }
    // The use of a uniform by each stage that declares it.
    let uses_of = |name: &str| -> Vec<i64> {
        list.iter()
            .filter_map(|st| st.default_uniforms.iter().find(|u| u.borrow().name == name).and_then(|u| u.borrow().use_))
            .map(|u| u.max)
            .collect()
    };
    // Activity of plain uniforms (GL 4.6 7.3.1): referenced by some stage; arrays used only with constant
    // indices are active up to the highest index. Explicit locations, opaque and built-in uniforms stay active.
    let mut active_size: IndexMap<String, i64> = IndexMap::new();
    if list.iter().all(|st| st.uniform_use) {
        for m in &members {
            let m = &m.decl;
            // Built-in state arrays used only with constant indices: active up to the highest one, as Mesa (piglit getuniform-03).
            if m.builtin {
                let uses = uses_of(&m.name);
                if m.ty.is_array() && !uses.is_empty() && uses.iter().all(|&u| u >= 0) {
                    active_size.insert(m.name.clone(), uses.iter().copied().max().unwrap_or(0) + 1);
                }
                continue;
            }
            // Uniforms with initializers stay active (as in Mesa; piglit uniform-initializer *-set-by-API).
            if m.location.is_some() || strip_opaque(&m.ty).is_none() || contains_opaque(&m.ty) || m.init.is_some() {
                continue;
            }
            let uses = uses_of(&m.name);
            if uses.is_empty() {
                active_size.insert(m.name.clone(), 0);
            } else if m.ty.is_array() && uses.iter().all(|&u| u >= 0) {
                active_size.insert(m.name.clone(), uses.iter().copied().max().unwrap_or(0) + 1);
            }
        }
    }
    // Image uniforms of the same name must also agree on their format qualifier (GL 4.6 section 7.6).
    let mut image_formats: IndexMap<String, String> = IndexMap::new();
    for st in &list {
        for im in &st.images {
            let im = im.borrow();
            if let Some(f) = image_formats.get(&im.gl_name) {
                if *f != im.format {
                    return Err(LinkError::new(format!("image uniform '{}' has different format qualifiers in different stages", im.gl_name)));
                }
            }
            image_formats.insert(im.gl_name.clone(), im.format.clone());
        }
    }
    // Inactive uniforms (statically used by no stage): no storage and no GL resource, but an explicit location
    // stays reserved (GL 4.6 section 7.6.1, e.g. an unused 4095-element array next to an implicit uniform).
    let mut inactive: IndexSet<String> = IndexSet::new();
    for m in &members {
        let m = &m.decl;
        // Uniforms with initializers stay active (as in Mesa; see activeSize above).
        if m.builtin || m.hidden || m.init.is_some() {
            continue;
        }
        let decl: Vec<&Rc<TranslatedStage>> = list.iter().filter(|st| st.default_uniforms.iter().any(|u| u.borrow().name == m.name)).collect();
        if !decl.is_empty() && decl.iter().all(|st| st.used_resources.as_ref().is_some_and(|r| !r.contains(&format!("uniform:{}", m.name)))) {
            inactive.insert(m.name.clone());
        }
    }
    // GL_MAX_*_UNIFORM_COMPONENTS of each stage (GL counts the components of the active uniforms it uses).
    for st in &list {
        let Some(max) = opts.max_uniform_components.as_ref().and_then(|l| l.get(&st.stage)).copied() else { continue };
        let mut n = 0;
        for u in &st.default_uniforms {
            let u = u.borrow();
            if u.builtin || inactive.contains(&u.name) {
                continue;
            }
            if let Some(t) = strip_opaque(&u.ty) {
                n += gl_components(&t);
            }
        }
        if n > max {
            return Err(LinkError::new(format!("the {} shader uses {} uniform components, more than its limit of {}", st.stage.as_str(), n, max)));
        }
    }
    // Active image uniforms (each array element counts) of each stage and of the program (GL 4.6 section 7.6).
    if let Some(lim) = &opts.max_image_uniforms {
        let mut combined = 0;
        for st in &list {
            if !lim.stages.contains_key(&st.stage) {
                continue;
            }
            let n = st.images.iter().filter(|im| st.used_resources.as_ref().map_or(true, |r| r.contains(&format!("uniform:{}", root_name(&im.borrow().gl_name))))).count() as i64;
            combined += n;
            if let Some(&max) = lim.stages.get(&st.stage) {
                if n > max {
                    return Err(LinkError::new(format!("the {} shader uses {} image uniforms, more than its limit of {}", st.stage.as_str(), n, max)));
                }
            }
        }
        if let Some(max_c) = lim.combined {
            if combined > max_c {
                return Err(LinkError::new(format!("the program uses {combined} image uniforms, more than GL_MAX_COMBINED_IMAGE_UNIFORMS ({max_c})")));
            }
        }
    }
    if let Some(lim) = &opts.max_texture_units {
        let mut combined = 0;
        for st in &list {
            let names: IndexSet<&str> = st
                .samplers
                .iter()
                .filter(|s| st.used_resources.as_ref().map_or(true, |r| r.contains(&format!("uniform:{}", root_name(&s.gl_name)))))
                .map(|s| s.gl_name.as_str())
                .collect();
            let n = names.len() as i64;
            combined += n;
            if let Some(&max) = lim.stages.get(&st.stage) {
                if n > max {
                    return Err(LinkError::new(format!("the {} shader uses {} samplers, more than its texture image unit limit of {}", st.stage.as_str(), n, max)));
                }
            }
        }
        if let Some(max_c) = lim.combined {
            if combined > max_c {
                return Err(LinkError::new(format!("the program uses {combined} samplers, more than GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS ({max_c})")));
            }
        }
    }
    for st in &list {
        if let Some(e) = st.link_errors.as_ref().and_then(|e| e.first()) {
            return Err(LinkError::new(format!("{} shader: {}", st.stage.as_str(), e)));
        }
    }
    // Atomic counters of all stages together (GL_MAX_COMBINED_ATOMIC_COUNTERS; each stage's limit is a compile-time
    // one: the counters of a binding fit in GL_MAX_ATOMIC_COUNTER_BUFFER_SIZE).
    if let Some(max) = &opts.max_combined_atomic_counters {
        let mut n = 0;
        let mut buffers = 0;
        for st in &list {
            let used = |key: &str| st.used_resources.as_ref().map_or(true, |r| r.contains(key));
            for ac in &st.atomic_counters {
                let ac = ac.borrow();
                if !used(&format!("ac:{}", ac.binding)) {
                    continue;
                }
                buffers += 1;
                for c in ac.counters.iter().flatten() {
                    if used(&format!("uniform:{}", c.name)) {
                        n += c.array_size.max(1);
                    }
                }
            }
        }
        if n > max.counters {
            return Err(LinkError::new(format!("the program uses {} atomic counters, more than GL_MAX_COMBINED_ATOMIC_COUNTERS ({})", n, max.counters)));
        }
        // Each stage's buffers count (GL 4.6 section 7.7: the sum over the stages).
        if buffers > max.buffers {
            return Err(LinkError::new(format!("the program uses {} atomic counter buffers, more than GL_MAX_COMBINED_ATOMIC_COUNTER_BUFFERS ({})", buffers, max.buffers)));
        }
    }
    // Active uniform / shader storage blocks of each stage and of the program (GL 4.6 sections 7.6.2, 7.8).
    for (is_ubo, lim, what) in [(true, &opts.max_uniform_blocks, "uniform"), (false, &opts.max_storage_blocks, "shader storage")] {
        let Some(lim) = lim else { continue };
        let kind = if is_ubo { crate::translator::stage_types::BlockKind::Ubo } else { crate::translator::stage_types::BlockKind::Ssbo };
        let mut combined = 0;
        for st in &list {
            let active: Vec<_> = st
                .blocks
                .iter()
                .filter(|b| {
                    let b = b.borrow();
                    // OpenGL ES: blocks of the shared and std140 layouts are active even when unused (ES 3.2 section 7.6.2.2).
                    let always_active = st.es_version != 0 && is_ubo && matches!(b.layout_name.as_deref(), Some("shared") | Some("std140"));
                    b.kind == kind && (st.used_resources.as_ref().map_or(true, |r| r.contains(&format!("block:{}", b.block_name))) || always_active)
                })
                .collect();
            let n = active.len() as i64;
            let max_size = opts.max_block_size.map(|m| if is_ubo { m.ubo } else { m.ssbo });
            if let Some(ms) = max_size {
                if let Some(big) = active.iter().find(|b| b.borrow().size > ms) {
                    let big = big.borrow();
                    return Err(LinkError::new(format!("{} block '{}' is {} bytes, more than the maximum block size {}", what, big.block_name, big.size, ms)));
                }
            }
            combined += n;
            if let Some(&max) = lim.stages.get(&st.stage) {
                if n > max {
                    return Err(LinkError::new(format!("the {} shader uses {} {} blocks, more than its limit of {}", st.stage.as_str(), n, what, max)));
                }
            }
        }
        if let Some(c) = lim.combined {
            if combined > c {
                return Err(LinkError::new(format!("the program uses {combined} {what} blocks, more than the combined limit of {c}")));
            }
        }
    }
    let mut offset = DRAW_HEADER_BYTES;
    for m in members.iter_mut() {
        let st = strip_opaque(m.decl.storage_type.as_ref().unwrap_or(&m.decl.ty));
        let Some(st) = st.filter(|_| !inactive.contains(&m.decl.name)) else {
            m.offset = -1;
            continue;
        };
        let l = layout_of(&st, BlockLayout::Std140).map_err(layout_err)?;
        offset = round_up(offset, l.align);
        m.offset = offset;
        offset += l.size;
    }
    let mut default_block_size = round_up(offset.max(DRAW_HEADER_BYTES), 16);

    // -- samplers & images (merged by GL name)
    let mut samplers: Vec<ProgramSampler> = Vec::new();
    let mut sampler_by_name: IndexMap<String, usize> = IndexMap::new();
    let mut images: Vec<ProgramImage> = Vec::new();
    let mut image_by_name: IndexMap<String, usize> = IndexMap::new();
    let mut image_stage_buffered: IndexMap<usize, Vec<(ShaderStage, bool)>> = IndexMap::new();
    // Explicit layout(binding) of each opaque uniform (must agree between stages).
    let mut binding_of: IndexMap<String, Option<i64>> = IndexMap::new();
    for st in &list {
        for s in &st.samplers {
            let psi = match sampler_by_name.get(&s.gl_name) {
                None => {
                    samplers.push(ProgramSampler { gl_name: s.gl_name.clone(), ty: s.ty, unit: s.binding.unwrap_or(0), vars: Vec::new() });
                    sampler_by_name.insert(s.gl_name.clone(), samplers.len() - 1);
                    binding_of.insert(s.gl_name.clone(), s.binding);
                    samplers.len() - 1
                }
                Some(&i) => {
                    let cur = binding_of.get(&s.gl_name).copied();
                    if s.binding.is_some() && cur != Some(None) && cur != Some(s.binding) {
                        return Err(LinkError::new(format!("uniform '{}' has different bindings in different stages", s.gl_name)));
                    } else if s.binding.is_some() && cur == Some(None) {
                        // Only a later stage declares layout(binding): it applies to the whole program.
                        samplers[i].unit = s.binding.unwrap_or(0);
                        binding_of.insert(s.gl_name.clone(), s.binding);
                    }
                    i
                }
            };
            samplers[psi].vars.push(SamplerVar { stage: st.stage, tex_var: s.tex_var.clone(), smp_var: s.smp_var.clone() });
        }
        for im in &st.images {
            let im = im.borrow();
            let pii = match image_by_name.get(&im.gl_name) {
                None => {
                    images.push(ProgramImage {
                        gl_name: im.gl_name.clone(), ty: im.ty, format: im.format.clone(), access: im.access, unit: im.binding.unwrap_or(0), vars: Vec::new(),
                        buffered: im.buffered, size_only: im.size_only, formatless: im.formatless,
                    });
                    image_by_name.insert(im.gl_name.clone(), images.len() - 1);
                    binding_of.insert(im.gl_name.clone(), im.binding);
                    images.len() - 1
                }
                Some(&i) => {
                    let cur = binding_of.get(&im.gl_name).copied();
                    if im.binding.is_some() && cur != Some(None) && cur != Some(im.binding) {
                        return Err(LinkError::new(format!("uniform '{}' has different bindings in different stages", im.gl_name)));
                    }
                    if im.binding.is_some() && cur == Some(None) {
                        images[i].unit = im.binding.unwrap_or(0);
                        binding_of.insert(im.gl_name.clone(), im.binding);
                    }
                    if images[i].access != im.access {
                        images[i].access = crate::translator::stage_types::ImageAccessKind::ReadWrite;
                    }
                    i
                }
            };
            if im.buffered {
                images[pii].buffered = true;
            }
            images[pii].vars.push(StageVar { stage: st.stage, wgsl_var: im.wgsl_var.clone() });
            image_stage_buffered.entry(pii).or_default().push((st.stage, im.buffered));
        }
    }
    if let Some(caps) = opts.storage_caps {
        for im in images.iter_mut() {
            if im.access == crate::translator::stage_types::ImageAccessKind::ReadWrite
                && !im.buffered
                && !im.size_only
                && !im.formatless
                && !crate::image_codec::native_image_access(&im.format, crate::image_codec::ImageAccess::ReadWrite, caps)
            {
                im.buffered = true;
            }
        }
    }
    // An image buffer-backed in one stage must be in all (one binding): retranslate the other stages.
    let mut mismatch: IndexMap<ShaderStage, Vec<String>> = IndexMap::new();
    for (pi, l) in &image_stage_buffered {
        if !images[*pi].buffered {
            continue;
        }
        for (stage, buffered) in l {
            if *buffered {
                continue;
            }
            mismatch.entry(*stage).or_default().push(root_name(&images[*pi].gl_name).to_string());
        }
    }
    // A stage can bind so many storage textures: the other images (which every stage must be able to have by the limits of the specification, more
    // than the device has perhaps) are buffer-backed.
    if let Some(max) = opts.max_storage_textures {
        for st in &list {
            let mut n = 0;
            for im in &st.images {
                let i = im.borrow();
                if i.buffered || i.size_only || !st.used_resources.as_ref().map_or(true, |r| r.contains(&format!("uniform:{}", root_name(&i.gl_name)))) {
                    continue;
                }
                n += 1;
                if n > max {
                    let name = root_name(&i.gl_name).to_string();
                    let names = mismatch.entry(st.stage).or_default();
                    if !names.contains(&name) {
                        names.push(name);
                    }
                }
            }
        }
    }
    if !mismatch.is_empty() {
        return Err(LinkError::buffered_image_mismatch(mismatch));
    }

    // Emulated sampler state table at the end of the default block.
    let sampler_state_offset = default_block_size;
    default_block_size += samplers.len() as i64 * SAMPLER_STATE_BYTES;
    // Dimensions of buffer-backed images (vec4<u32>: width, height, layers, row pitch).
    let image_state_offset = default_block_size;
    default_block_size += images.len() as i64 * 16;
    // Subroutine selections (vec4<u32> per subroutine uniform location, .x = subroutine index).
    let subroutine_state_offset = default_block_size;
    let mut subroutine_base: IndexMap<ShaderStage, i64> = IndexMap::new();
    let mut subroutine_entries = 0i64;
    for st in &list {
        let Some(sub) = st.subroutines.as_ref().filter(|s| s.num_locations != 0) else { continue };
        subroutine_base.insert(st.stage, subroutine_entries);
        subroutine_entries += sub.num_locations;
    }
    default_block_size += subroutine_entries * 16;

    // -- uniforms (GL reflection) and locations
    let mut uniforms: Vec<UniformInfo> = Vec::new();
    let mut builtin_uniforms: Vec<BuiltinUniformLeaf> = Vec::new();
    // Explicit locations of inactive uniforms: [first, count].
    let mut reserved_locations: Vec<(i64, i64)> = Vec::new();
    for m in &members {
        let d = &m.decl;
        if inactive.contains(&d.name) {
            if let Some(loc) = d.location {
                let mut leaves: Vec<Leaf> = Vec::new();
                enumerate_leaves(&d.name, &d.ty, 0, BlockLayout::Std140, &mut leaves)?;
                reserved_locations.push((loc, leaves.iter().map(|l| l.size).sum()));
            }
            continue;
        }
        let mut leaves: Vec<Leaf> = Vec::new();
        enumerate_leaves(&d.name, &d.ty, m.offset, BlockLayout::Std140, &mut leaves)?;
        if let Some(stt) = &d.storage_type {
            // Offsets and strides of the stored (float) value.
            let mut stored: Vec<Leaf> = Vec::new();
            enumerate_leaves(&d.name, stt, m.offset, BlockLayout::Std140, &mut stored)?;
            for (i, l) in leaves.iter_mut().enumerate() {
                if let Some(s) = stored.get(i) {
                    l.offset = s.offset;
                    l.array_stride = s.array_stride;
                    l.matrix_stride = s.matrix_stride;
                }
            }
        }
        if d.builtin {
            // Compatibility state uniforms: active (unless only emulation uses them) but without a location.
            let act = active_size.get(&d.name).copied();
            for leaf in &leaves {
                builtin_uniforms.push(BuiltinUniformLeaf {
                    name: leaf.name.clone(), ty: leaf.ty.clone(), size: leaf.size, offset: leaf.offset, array_stride: leaf.array_stride, matrix_stride: leaf.matrix_stride,
                });
                let mm = if act.is_some() { leading_index(&leaf.name[d.name.len().min(leaf.name.len())..]) } else { None };
                if !d.hidden && !mm.is_some_and(|i| i >= act.unwrap_or(0)) {
                    let size = match act {
                        Some(a) if leaf.size > 1 && leaf.name == format!("{}[0]", d.name) => leaf.size.min(a),
                        _ => leaf.size,
                    };
                    uniforms.push(UniformInfo {
                        name: leaf.name.clone(), ty: leaf.ty.clone(), gl_type: gl_type_enum(&leaf.ty), size, offset: leaf.offset, array_stride: leaf.array_stride,
                        matrix_stride: leaf.matrix_stride, block_index: -1, location: -1, sampler_index: None, image_index: None, atomic_counter_binding: None,
                        builtin: true, half_as_float: false,
                    });
                }
            }
            continue;
        }
        let act = active_size.get(&d.name).copied();
        if act == Some(0) {
            continue;
        }
        for leaf in leaves.iter_mut() {
            if let Some(a) = act {
                // Elements beyond the highest used constant index are inactive.
                if let Some(i) = leading_index(&leaf.name[d.name.len().min(leaf.name.len())..]) {
                    if i >= a {
                        continue;
                    }
                }
                if leaf.size > 1 && leaf.name == format!("{}[0]", d.name) {
                    leaf.size = leaf.size.min(a);
                }
            }
            let mut info = UniformInfo {
                name: leaf.name.clone(), ty: leaf.ty.clone(), gl_type: gl_type_enum(&leaf.ty), size: leaf.size, offset: leaf.offset, array_stride: leaf.array_stride,
                matrix_stride: leaf.matrix_stride, block_index: -1, location: -1, sampler_index: None, image_index: None, atomic_counter_binding: None, builtin: false,
                half_as_float: d.storage_type.is_some() && contains_half(&leaf.ty),
            };
            match &leaf.ty {
                GType::Sampler(_) => info.sampler_index = Some(samplers.iter().position(|s| s.gl_name == leaf.name).map_or(-1, |i| i as i64)),
                GType::Image(_) => info.image_index = Some(images.iter().position(|s| s.gl_name == leaf.name).map_or(-1, |i| i as i64)),
                _ => {}
            }
            uniforms.push(info);
        }
    }
    // gl_DepthRange (compatibility profile; read from the per-draw header): active built-in uniforms without storage.
    if list.iter().any(|st| st.used_resources.as_ref().is_some_and(|r| r.contains("builtin:gl_DepthRange"))) {
        for f in ["near", "far", "diff"] {
            uniforms.push(UniformInfo {
                name: format!("gl_DepthRange.{f}"), ty: GType::Scalar(ScalarKind::Float), gl_type: 0x1406, size: 1, offset: 0, array_stride: 0, matrix_stride: 0,
                block_index: -1, location: -1, sampler_index: None, image_index: None, atomic_counter_binding: None, builtin: true, half_as_float: false,
            });
        }
    }
    // Assign locations.
    let mut locations: Vec<Option<UniformLocationInfo>> = Vec::new();
    let mut taken_loc: IndexSet<i64> = IndexSet::new();
    let mut inactive_locations: BTreeSet<i64> = BTreeSet::new();
    let max_uniform_locations = opts.max_uniform_locations.unwrap_or(MAX_UNIFORM_LOCATIONS);
    let mut explicit_base: IndexMap<String, i64> = IndexMap::new();
    for m in &members {
        if let Some(l) = m.decl.location {
            explicit_base.insert(m.decl.name.clone(), l);
        }
    }
    // Explicit: consecutive per declaration.
    {
        let mut per_decl: IndexMap<String, i64> = IndexMap::new();
        for i in 0..uniforms.len() {
            let root = root_name(&uniforms[i].name).to_string();
            let Some(&base) = explicit_base.get(&root) else { continue };
            let cur = per_decl.get(&root).copied().unwrap_or(base);
            let size = uniforms[i].size;
            uniforms[i].location = cur;
            if cur + size > max_uniform_locations {
                return Err(LinkError::new(format!("uniform '{}' location {} exceeds GL_MAX_UNIFORM_LOCATIONS", uniforms[i].name, cur + size - 1)));
            }
            for e in 0..size {
                if taken_loc.contains(&(cur + e)) {
                    return Err(LinkError::new(format!("uniform location {} is assigned to more than one uniform", cur + e)));
                }
                set_location(&mut locations, cur + e, UniformLocationInfo { uniform: i as i64, element: e });
                taken_loc.insert(cur + e);
            }
            per_decl.insert(root, cur + size);
        }
        for (first, n) in &reserved_locations {
            if first + n > max_uniform_locations {
                return Err(LinkError::new(format!("uniform location {} exceeds GL_MAX_UNIFORM_LOCATIONS", first + n - 1)));
            }
            for e in 0..*n {
                if taken_loc.contains(&(first + e)) {
                    return Err(LinkError::new(format!("uniform location {} is assigned to more than one uniform", first + e)));
                }
                taken_loc.insert(first + e);
                inactive_locations.insert(first + e);
            }
        }
    }
    let mut next_loc = 0i64;
    for i in 0..uniforms.len() {
        if uniforms[i].location >= 0 || uniforms[i].builtin {
            continue;
        }
        let size = uniforms[i].size;
        // The limit check below only gets worse while the scan advances `next_loc`: fail first (a hostile array size
        // would otherwise scan billions of locations).
        if next_loc.saturating_add(size) > max_uniform_locations {
            return Err(LinkError::new("the uniforms need more than GL_MAX_UNIFORM_LOCATIONS locations"));
        }
        while (0..size).any(|e| taken_loc.contains(&(next_loc + e))) {
            next_loc += 1;
        }
        uniforms[i].location = next_loc;
        if next_loc + size > max_uniform_locations {
            return Err(LinkError::new("the uniforms need more than GL_MAX_UNIFORM_LOCATIONS locations"));
        }
        for e in 0..size {
            set_location(&mut locations, next_loc + e, UniformLocationInfo { uniform: i as i64, element: e });
            taken_loc.insert(next_loc + e);
        }
        next_loc += size;
    }

    // Initial values from uniform initializers (flattened scalars written with the std140 layout).
    let default_init = default_init(&members)?;

    // -- blocks and atomic counters (block members and counters are also active uniforms)
    let (uniform_blocks, storage_blocks) = link_blocks(&list, &by_name, &mut uniforms)?;
    let atomic_counter_buffers = link_atomic_counters(&list, &by_name, &mut uniforms)?;

    // -- attributes
    let attributes = match &vs {
        Some(vs) => link_attributes(vs, &list, opts)?,
        None => Vec::new(),
    };

    // -- fragment outputs
    let (frag_outputs, frag_outputs_reflect) = match &fs {
        Some(fs) => link_frag_outputs(fs, opts)?,
        None => (Vec::new(), None),
    };

    let mut layout = ProgramLayout {
        stages: stages.clone(),
        attributes,
        frag_outputs,
        frag_outputs_reflect,
        uniforms,
        locations,
        inactive_locations: if inactive_locations.is_empty() { None } else { Some(inactive_locations) },
        default_block_size,
        sampler_state_offset,
        image_state_offset,
        subroutine_state_offset,
        subroutine_base,
        default_members: members,
        default_init,
        samplers,
        images,
        uniform_blocks,
        storage_blocks,
        atomic_counter_buffers,
        workgroup_size: match &cs {
            Some(c) => if c.variable_group_size { [0, 0, 0] } else { c.workgroup_size },
            None => [1, 1, 1],
        },
        variable_group_size: cs.as_ref().is_some_and(|c| c.variable_group_size),
        varyings: Default::default(),
        builtin_uniforms,
    };
    check_stage_interfaces(vs.as_deref(), tcs.as_deref(), tes.as_deref(), gs.as_deref())?;
    let raster = gs.as_ref().or(tes.as_ref()).or(vs.as_ref());
    if let (Some(r), Some(f)) = (raster, &fs) {
        layout.varyings = Rc::new(match_varyings(r, f, false, false)?);
    }
    Ok(layout)
}
