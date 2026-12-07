//! Attributes, fragment outputs and stage interface checks of a program. Part of
//! `src/glsl/linker/link-program.ts` (`linkProgram`, "-- attributes", "-- fragment outputs" and the geometry /
//! tessellation interface matching at the end).
use std::rc::Rc;

use indexmap::{IndexMap, IndexSet};

use crate::linker::io::{allocate, allocate_default, gl_type_enum, LinkError};
use crate::linker::matching::{check_group_match, check_interface_blocks, check_io_qualifiers, io_type_equals, match_producer, unmatched_input_error};
use crate::linker::types::{AttributeInfo, FragOutputInfo, LinkOptions};
use crate::translator::stage_types::InterfaceVar;
use crate::translator::{array_element_count, array_leaf, attrib_location_count, location_count, TranslatedStage};
use crate::types::{is64_kind, scalar_kind, GType, ScalarKind};

/// The vertex shader's attributes with their locations.
pub(crate) fn link_attributes(vs: &TranslatedStage, list: &[Rc<TranslatedStage>], opts: &LinkOptions) -> Result<Vec<AttributeInfo>, LinkError> {
    let mut attributes: Vec<AttributeInfo> = Vec::new();
    let mut fixed: Vec<i64> = Vec::new();
    let all: Vec<InterfaceVar> = vs.inputs.iter().map(|v| v.borrow().clone()).collect();
    let user: Vec<&InterfaceVar> = all.iter().filter(|v| v.builtin_slot.is_none()).collect();
    // Compatibility built-in attributes: gl_Vertex first, so that it gets location 0 when it is free.
    let mut builtins: Vec<&InterfaceVar> = all.iter().filter(|v| v.builtin_slot.is_some()).collect();
    builtins.sort_by_key(|v| v.builtin_slot.unwrap_or(0));
    // Generic attribute 0 aliases gl_Vertex: it is not assigned automatically to another attribute then.
    if builtins.iter().any(|v| v.name == "gl_Vertex") {
        fixed.push(0);
    }
    let inputs: Vec<(&InterfaceVar, Option<i64>)> = user
        .iter()
        .map(|v| (*v, v.location.or_else(|| opts.attrib_locations.as_ref().and_then(|m| m.get(&v.name)).copied())))
        .collect();
    // GL 4.6 section 11.1.1: the link fails if the vertex shader uses both gl_Vertex and an attribute bound (by
    // glBindAttribLocation or in the shader) to generic attribute 0, which aliases it.
    if fixed.contains(&0) {
        if let Some((v, _)) = inputs.iter().find(|(v, l)| *l == Some(0) && v.referenced) {
            return Err(LinkError::new(format!("attribute '{}' is bound to generic attribute 0, which gl_Vertex uses", v.name)));
        }
    }
    // Statically used attributes get locations first: unused ones (inactive, location -1 when none is left) must not
    // push used ones past GL_MAX_VERTEX_ATTRIBS.
    let mut order: Vec<usize> = (0..inputs.len()).collect();
    order.sort_by_key(|&i| !inputs[i].0.referenced);
    let alloc_vars: Vec<(Option<i64>, &GType)> = order.iter().map(|&i| (inputs[i].1, &inputs[i].0.ty)).collect();
    let sorted_locs = allocate(&alloc_vars, &fixed, &attrib_location_count)?;
    let mut locs = vec![0i64; inputs.len()];
    for (k, &i) in order.iter().enumerate() {
        locs[i] = sorted_locs[k];
    }
    let auto_loc: IndexSet<&str> = inputs.iter().filter(|(_, l)| l.is_none()).map(|(v, _)| v.name.as_str()).filter(|n| !n.is_empty()).collect();
    for (i, (v, _)) in inputs.iter().enumerate() {
        let leaf = if v.ty.is_array() { array_leaf(&v.ty) } else { v.ty.clone() };
        attributes.push(AttributeInfo {
            name: v.name.clone(),
            gl_type: gl_type_enum(&leaf),
            ty: leaf,
            size: if v.ty.is_array() { array_element_count(&v.ty) } else { 1 },
            location: locs[i],
            referenced: v.referenced,
            slot: None,
            component: v.component.filter(|c| *c != 0),
        });
    }
    if !builtins.is_empty() {
        let mut taken: IndexSet<i64> = IndexSet::new();
        for a in &attributes {
            for i in 0..attrib_location_count(&a.ty) * a.size {
                taken.insert(a.location + i);
            }
        }
        let mut next = 0i64;
        for v in &builtins {
            while taken.contains(&next) {
                next += 1;
            }
            taken.insert(next);
            attributes.push(AttributeInfo {
                name: v.name.clone(), ty: v.ty.clone(), gl_type: gl_type_enum(&v.ty), size: 1, location: next, referenced: v.referenced, slot: v.builtin_slot,
                component: None,
            });
        }
    }
    // Attributes may share a location with layout(component) when their components do not overlap (any types:
    // GLSL 4.60 section 4.4.1 lets vertex inputs alias).
    let mut used: IndexMap<i64, (String, i64)> = IndexMap::new();
    for a in attributes.iter_mut() {
        let n = if let GType::Vector(_, n) = &a.ty { *n as i64 } else { 1 };
        let dbl = !matches!(a.ty, GType::Matrix(_)) && is64_kind(scalar_kind(&a.ty));
        let mask = if matches!(a.ty, GType::Matrix(_)) || dbl { 0xf } else { ((1i64 << n) - 1) << a.component.unwrap_or(0) };
        let count = attrib_location_count(&a.ty) * a.size;
        if let Some(max) = opts.max_vertex_attribs {
            if !a.referenced && a.slot.is_none() && auto_loc.contains(a.name.as_str()) && a.location + count > max {
                a.location = -1;
                continue;
            }
        }
        for i in 0..count {
            if let Some(max) = opts.max_vertex_attribs {
                if a.location + i >= max {
                    return Err(LinkError::new(format!("too many vertex attributes: '{}' needs location {} (GL_MAX_VERTEX_ATTRIBS is {})", a.name, a.location + i, max)));
                }
            }
            let u = used.get(&(a.location + i));
            // Desktop GLSL and ESSL 1.00 let vertex inputs alias (only one of them is meant to be read: ES 2.0 section
            // 2.10.4); ESSL 3.00+ does not (ES 3.2 section 11.1.1).
            if let Some((uname, umask)) = u {
                if umask & mask != 0 && list.iter().any(|st| st.es_version >= 300) {
                    return Err(LinkError::new(format!("attributes '{}' and '{}' overlap at location {}", uname, a.name, a.location + i)));
                }
            }
            let entry = match u {
                Some((n, m)) => (n.clone(), m | mask),
                None => (a.name.clone(), mask),
            };
            used.insert(a.location + i, entry);
        }
    }
    Ok(attributes)
}

/// The fragment shader's outputs (and the declared outputs of location groups), with locations.
pub(crate) fn link_frag_outputs(fs: &TranslatedStage, opts: &LinkOptions) -> Result<(Vec<FragOutputInfo>, Option<Vec<FragOutputInfo>>), LinkError> {
    let mut frag_outputs: Vec<FragOutputInfo> = Vec::new();
    let mut reflect: Option<Vec<FragOutputInfo>> = None;
    // A shader writing gl_FragColor / gl_FragData cannot also write user outputs (GLSL 1.30 section 7.2): user
    // outputs it declares without using are inactive (they would collide with location 0).
    let builtin_color = fs.builtin_outputs.contains("gl_FragColor") || fs.builtin_outputs.contains("gl_FragData");
    let frag_loc = |name: &str| opts.frag_data_locations.as_ref().and_then(|m| m.get(name)).copied();
    // (the output, location, index)
    let mut outs: Vec<(InterfaceVar, Option<i64>, i64)> = fs
        .outputs
        .iter()
        .map(|v| v.borrow().clone())
        .filter(|v| !builtin_color || v.referenced)
        .map(|v| {
            let b = frag_loc(&v.name);
            let location = v.location.or(b.map(|x| x.0));
            let index = v.index.or(b.map(|x| x.1)).unwrap_or(0);
            (v, location, index)
        })
        .collect();
    if outs.len() == 1 && outs[0].1.is_none() {
        outs[0].1 = Some(0);
    }
    let alloc_vars: Vec<(Option<i64>, &GType)> = outs.iter().map(|(v, l, _)| (*l, &v.ty)).collect();
    let locs = allocate_default(&alloc_vars, &[])?;
    for (i, (v, _, index)) in outs.iter().enumerate() {
        frag_outputs.push(FragOutputInfo {
            name: v.name.clone(), ty: v.ty.clone(), location: locs[i], index: *index, accessor: v.accessor.clone(), component: None, broadcast: false, fetch: v.fetch,
        });
    }
    // GL 4.6 15.2.3: a fragment output whose locations reach MAX_DRAW_BUFFERS (MAX_DUAL_SOURCE_DRAW_BUFFERS
    // for index 1) fails the link.
    for o in &frag_outputs {
        let max = if o.index != 0 { 1 } else { 8 };
        if o.location + location_count(&o.ty) > max {
            return Err(LinkError::new(format!(
                "fragment output '{}' needs locations beyond the {}draw buffers",
                o.name,
                if o.index != 0 { "dual-source " } else { "" }
            )));
        }
    }
    // Two outputs (or array elements) bound to the same location and index fail the link (GL 4.6 15.2.3).
    let mut taken: IndexMap<String, String> = IndexMap::new();
    for o in &frag_outputs {
        for k in 0..location_count(&o.ty) {
            let key = format!("{}:{}", o.location + k, o.index);
            if let Some(prev) = taken.get(&key) {
                return Err(LinkError::new(format!("fragment outputs '{}' and '{}' use the same location {}", prev, o.name, o.location + k)));
            }
            taken.insert(key, o.name.clone());
        }
    }
    if let Some(io) = &fs.io_reflect {
        reflect = Some(
            io.outputs
                .iter()
                .map(|v| {
                    let v = v.borrow();
                    let b = frag_loc(&v.name);
                    FragOutputInfo {
                        name: v.name.clone(), ty: v.ty.clone(), location: v.location.or(b.map(|x| x.0)).unwrap_or(0), index: v.index.or(b.map(|x| x.1)).unwrap_or(0),
                        accessor: v.accessor.clone(), component: v.component.filter(|c| *c != 0), broadcast: false, fetch: false,
                    }
                })
                .collect(),
        );
    }
    let vec4 = GType::Vector(ScalarKind::Float, 4);
    // gl_FragColor is written to every color buffer (GLSL 1.10 7.2).
    if fs.builtin_outputs.contains("gl_FragColor") {
        frag_outputs.push(FragOutputInfo {
            name: "gl_FragColor".into(), ty: vec4.clone(), location: 0, index: 0, accessor: "gl_FragColor".into(), component: None, broadcast: true, fetch: false,
        });
    }
    if fs.builtin_outputs.contains("gl_FragData") {
        for i in 0..8 {
            frag_outputs.push(FragOutputInfo {
                name: format!("gl_FragData[{i}]"), ty: vec4.clone(), location: i, index: 0, accessor: format!("gl_FragData[{i}]"), component: None, broadcast: false,
                fetch: false,
            });
        }
    }
    // EXT_blend_func_extended adds the ESSL 1.00 secondary source at index 1.
    for name in ["gl_SecondaryFragColorEXT", "gl_SecondaryFragDataEXT"] {
        if fs.builtin_outputs.contains(name) {
            frag_outputs.push(FragOutputInfo {
                name: if name.ends_with("DataEXT") { format!("{name}[0]") } else { name.into() },
                ty: vec4.clone(), location: 0, index: 1,
                accessor: if name.ends_with("DataEXT") { format!("{name}[0]") } else { name.into() },
                component: None, broadcast: false, fetch: false,
            });
        }
    }
    Ok((frag_outputs, reflect))
}

/// Geometry and tessellation stage interfaces match by name (per-vertex arrays and patch variables).
pub(crate) fn check_stage_interfaces(
    vs: Option<&TranslatedStage>,
    tcs: Option<&TranslatedStage>,
    tes: Option<&TranslatedStage>,
    gs: Option<&TranslatedStage>,
) -> Result<(), LinkError> {
    if let Some(gs) = gs {
        // Vertex outputs feed geometry inputs by name.
        let prev = tes.or(vs);
        if let Some(prev) = prev {
            check_interface_blocks(&prev.outputs, &gs.inputs)?;
            for inp in &gs.inputs {
                let out = match_producer(&prev.outputs, &gs.inputs, inp, false);
                // Inputs without a matching output read zero (GL only rejects statically used ones; OpenGL ES rejects them).
                let Some(out) = out else {
                    if gs.es_version != 0 && unmatched_input_error(&inp.borrow(), true) {
                        return Err(LinkError::new(format!("geometry input '{}' is not written by the {} shader", inp.borrow().name, prev.stage.as_str())));
                    }
                    continue;
                };
                let (o, i) = (out.borrow(), inp.borrow());
                if !io_type_equals(&o.ty, &i.ty) {
                    return Err(LinkError::new(format!("type mismatch for '{}' between {} and geometry shaders", i.name, prev.stage.as_str())));
                }
                check_group_match(&o, &i)?;
                check_io_qualifiers(&o, &i, gs)?;
            }
        }
    }
    // Tessellation interfaces match by name (per-vertex arrays and patch variables).
    let chain: [(Option<&TranslatedStage>, Option<&TranslatedStage>); 2] = [(vs, tcs.or(tes)), (tcs, if tcs.is_some() { tes } else { None })];
    for (a, b) in chain {
        let (Some(a), Some(b)) = (a, b) else { continue };
        check_interface_blocks(&a.outputs, &b.inputs)?;
        for inp in &b.inputs {
            let out = match_producer(&a.outputs, &b.inputs, inp, false);
            let Some(out) = out else {
                if unmatched_input_error(&inp.borrow(), b.es_version != 0) {
                    return Err(LinkError::new(format!("{} input '{}' is not written by the {} shader", b.stage.as_str(), inp.borrow().name, a.stage.as_str())));
                }
                continue;
            };
            let (o, i) = (out.borrow(), inp.borrow());
            if !io_type_equals(&o.ty, &i.ty) {
                return Err(LinkError::new(format!("type mismatch for '{}' between {} and {}", i.name, a.stage.as_str(), b.stage.as_str())));
            }
            check_group_match(&o, &i)?;
            check_io_qualifiers(&o, &i, b)?;
        }
    }
    Ok(())
}
