//! Interface matching: stage interface checks and vertex output to fragment input matching. Ports
//! `src/glsl/linker/matching.ts` (plus `matchProducer` of `geometry.ts`, which needs `io_type_equals` and is used by
//! `link_program`; the geometry port should re-export it).
use std::rc::Rc;
use std::sync::LazyLock;

use indexmap::{IndexMap, IndexSet};
use regex::Regex;

use crate::linker::io::LinkError;
use crate::linker::types::{StageMap, VaryingAssignment, PRIMITIVE_SHADING_RATE};
use crate::linker::varyings::{max_varying_locations, varying_component_count};
use crate::translator::stage_types::{InterfaceVar, InterfaceVarRef, InterpolationKind};
use crate::translator::{array_leaf, location_count, location_leaves, ShaderStage, TranslatedStage};
use crate::types::{scalar_kind, type_equals, type_name, GType, ScalarKind};

/// EXT_fragment_shading_rate_primitive: when the last pre-rasterization stage writes gl_PrimitiveShadingRateEXT,
/// the fragment stage gets a hidden flat input of it (private `_wpsr`).
/// The result is a new map whose fragment stage is a copy of the original with the extra input (TS: object spread).
pub fn with_primitive_shading_rate(stages: &StageMap) -> StageMap {
    let fs = stages.get(&ShaderStage::Fragment);
    let last = stages.get(&ShaderStage::Geometry).or_else(|| stages.get(&ShaderStage::TessEvaluation)).or_else(|| stages.get(&ShaderStage::Vertex));
    let (Some(fs), Some(last)) = (fs, last) else { return stages.clone() };
    if fs.inputs.iter().any(|v| v.borrow().name == PRIMITIVE_SHADING_RATE) || !last.outputs.iter().any(|o| o.borrow().name == PRIMITIVE_SHADING_RATE) {
        return stages.clone();
    }
    let mut input = InterfaceVar::new(PRIMITIVE_SHADING_RATE, GType::Scalar(ScalarKind::Int), None, "_wpsr", InterpolationKind::Flat);
    input.referenced = true;
    input.hidden = true;
    let mut fs2 = (**fs).clone();
    fs2.inputs.push(input.into_ref());
    let mut res = stages.clone();
    res.insert(ShaderStage::Fragment, Rc::new(fs2));
    res
}

/// Interface types match structurally: structures by their members (names and types), not their type names.
pub fn io_type_equals(a: &GType, b: &GType) -> bool {
    match (a, b) {
        (GType::Struct(x), GType::Struct(y)) => {
            x.fields.len() == y.fields.len() && x.fields.iter().zip(&y.fields).all(|(f, g)| f.name == g.name && io_type_equals(&f.ty, &g.ty))
        }
        (GType::Array(x, n), GType::Array(y, m)) => n == m && io_type_equals(x, y),
        _ => type_equals(a, b) && type_name(a) == type_name(b),
    }
}

/// An input without an output of the previous stage is a link error when it is statically used, not an interface
/// block member and has no explicit location (desktop GLSL; it reads undefined values otherwise); legacy varyings
/// read zero.
pub fn unmatched_input_error(inp: &InterfaceVar, es: bool) -> bool {
    if inp.legacy {
        return false;
    }
    // OpenGL ES: an input block needs a matching output block, used or not (ES 3.2 section 7.4.1).
    if es && inp.name.contains('.') && !inp.name.starts_with("gl_") {
        return true;
    }
    if !inp.referenced {
        return false;
    }
    // OpenGL ES: every statically used input needs an output.
    es || (inp.location.is_none() && !inp.name.contains('.'))
}

/// Matched location groups (variables sharing locations with layout(component)): every input of the group has an
/// output at the same location and component, of the same type (GLSL 4.60 section 4.3.4).
pub fn check_group_match(out: &InterfaceVar, inp: &InterfaceVar) -> Result<(), LinkError> {
    if inp.group_members.is_none() && out.group_members.is_none() {
        return Ok(());
    }
    let outs: IndexSet<&String> = out.group_members.iter().flatten().collect();
    // (`${inp.location}`: JS prints a null location as "null".)
    let loc = inp.location.map(|l| l.to_string()).unwrap_or_else(|| "null".into());
    for m in inp.group_members.iter().flatten() {
        if !outs.contains(m) {
            return Err(LinkError::new(format!("the inputs at location {loc} do not match the outputs of the previous stage (location, component and type)")));
        }
    }
    if inp.group_members.is_none() || out.group_members.is_none() {
        return Err(LinkError::new(format!("the inputs at location {loc} do not match the outputs of the previous stage (component qualifiers)")));
    }
    Ok(())
}

struct Used {
    name: String,
    mask: i64,
    kind: String,
    interp: String,
}

/// Location / component aliasing among the explicitly located variables of one interface (GLSL 4.60 section
/// 4.4.1): overlapping components, or location aliases of different numerical types, widths, interpolation or
/// auxiliary storage (centroid, sample, patch; not for fragment outputs) are link errors.
pub fn check_location_aliasing(list: &[InterfaceVarRef], varying: bool) -> Result<(), LinkError> {
    let mut used: IndexMap<String, Used> = IndexMap::new();
    for v in list {
        let v = v.borrow();
        let Some(vloc) = v.location else { continue };
        if v.hidden || v.name.starts_with("gl_") {
            continue;
        }
        let leaf = array_leaf(&v.ty);
        let sk: String = match &leaf {
            GType::Matrix(m) => if m.d { "double".into() } else { "float".into() },
            GType::Struct(_) => "struct".into(),
            other => scalar_kind(other).map(|s| s.as_str().to_string()).unwrap_or_default(),
        };
        let kind = if sk == "uint" { "int".to_string() } else { sk };
        let interp = if varying {
            format!("{}|{}", v.aux_qual.as_deref().unwrap_or("smooth"), if v.patch { "patch" } else { "" })
        } else {
            String::new()
        };
        let mut masks: IndexMap<i64, i64> = IndexMap::new();
        if matches!(leaf, GType::Struct(_)) {
            for k in 0..location_count(&v.ty) {
                masks.insert(k, 0xf);
            }
        } else {
            for l in location_leaves(&v.ty, "") {
                let c = l.comp + v.component.unwrap_or(0);
                let prev = masks.get(&l.loc).copied().unwrap_or(0);
                masks.insert(l.loc, prev | (((1i64 << l.n) - 1) << c));
            }
        }
        for (k, mask) in masks {
            let key = format!("{}|{}", v.index.unwrap_or(0), vloc + k);
            if let Some(u) = used.get(&key) {
                if u.name != v.name {
                    if u.mask & mask != 0 {
                        return Err(LinkError::new(format!("'{}' and '{}' use the same location {}", v.name, u.name, vloc + k)));
                    }
                    if u.kind != kind {
                        return Err(LinkError::new(format!("'{}' and '{}' share location {} with different types", v.name, u.name, vloc + k)));
                    }
                    if u.interp != interp {
                        return Err(LinkError::new(format!(
                            "'{}' and '{}' share location {} with different interpolation or auxiliary storage qualifiers",
                            v.name, u.name, vloc + k
                        )));
                    }
                }
            }
            let (uname, umask) = match used.get(&key) {
                Some(u) => (u.name.clone(), u.mask),
                None => (v.name.clone(), 0),
            };
            used.insert(key, Used { name: uname, mask: umask | mask, kind: kind.clone(), interp: interp.clone() });
        }
    }
    Ok(())
}

/// GLSL 4.60 section 4.3.9: a block matched between stages declares the same members (names and types) in the
/// same order in both.
pub fn check_interface_blocks(outputs: &[InterfaceVarRef], inputs: &[InterfaceVarRef]) -> Result<(), LinkError> {
    static BRACKET: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[.*$").unwrap());
    static SHAPE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(\w+)((?:\[\d+\])*)\.").unwrap());
    static DIM: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[(\d+)\]").unwrap());
    let members = |vars: &[InterfaceVarRef]| -> IndexMap<String, Vec<String>> {
        let mut m: IndexMap<String, Vec<String>> = IndexMap::new();
        for v in vars {
            let v = v.borrow();
            let Some(dot) = v.name.find('.') else { continue };
            if v.name.starts_with("gl_") {
                continue;
            }
            let block = BRACKET.replace(&v.name[..dot], "").into_owned();
            let entry = format!("{}:{}", &v.name[dot + 1..], type_name(&v.ty));
            let list = m.entry(block).or_default();
            if !list.contains(&entry) {
                list.push(entry);
            }
        }
        m
    };
    let outs = members(outputs);
    for (block, list) in members(inputs) {
        if let Some(o) = outs.get(&block) {
            if o.join(",") != list.join(",") {
                return Err(LinkError::new(format!("interface block '{block}' is declared with different members in different stages")));
            }
        }
    }
    // Arrays of blocks: the same array size on both sides (the per-vertex arrays of geometry / tessellation inputs are
    // not block arrays of the previous stage).
    let shapes = |vars: &[InterfaceVarRef]| -> IndexMap<String, String> {
        let mut m: IndexMap<String, Vec<i64>> = IndexMap::new();
        for v in vars {
            let v = v.borrow();
            // (The shape ends in a dot: a name without one is no block member, and needs no regex.)
            if !v.name.contains('.') {
                continue;
            }
            let Some(r) = SHAPE.captures(&v.name) else { continue };
            if v.name.starts_with("gl_") {
                continue;
            }
            let dims = m.entry(r[1].to_string()).or_default();
            for (k, x) in DIM.captures_iter(&r[2]).enumerate() {
                let n: i64 = x[1].parse().unwrap_or(i64::MAX - 1);
                if k >= dims.len() {
                    dims.resize(k + 1, 0);
                }
                dims[k] = dims[k].max(n + 1);
            }
        }
        m.into_iter().map(|(k, v)| (k, v.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(","))).collect()
    };
    let out_shapes = shapes(outputs);
    for (block, n) in shapes(inputs) {
        if let Some(o) = out_shapes.get(&block) {
            if *o != n {
                return Err(LinkError::new(format!(
                    "interface block '{block}' is declared as arrays of different sizes (or array and non-array) in different stages"
                )));
            }
        }
    }
    Ok(())
}

/// Qualifiers an input and its output must agree on (Mesa's rules): sample and patch always, invariance of the
/// output before GLSL 4.20 (ESSL 3.00), explicit interpolation qualifiers before GLSL 4.40 (desktop).
pub fn check_io_qualifiers(out: &InterfaceVar, inp: &InterfaceVar, consumer: &TranslatedStage) -> Result<(), LinkError> {
    if out.legacy || inp.legacy || out.hidden || inp.hidden {
        return Ok(());
    }
    let decl = |v: &InterfaceVar| -> Vec<String> { v.aux_qual.as_deref().unwrap_or("smooth").split(' ').map(String::from).collect() };
    let od = decl(out);
    let id = decl(inp);
    let (oi, oa) = (&od[0], &od[1..]);
    let (ii, ia) = (&id[0], &id[1..]);
    if oa.iter().any(|x| x == "sample") != ia.iter().any(|x| x == "sample") {
        return Err(LinkError::new(format!("'{}' is declared with and without the sample qualifier in different stages", inp.name)));
    }
    if out.patch != inp.patch {
        return Err(LinkError::new(format!("'{}' is declared with and without the patch qualifier in different stages", inp.name)));
    }
    let es = consumer.es_version != 0;
    // (An invariant output needs an invariant input; an invariant input of a variant output is accepted, as Mesa.)
    if out.invariant && !inp.invariant && (if es { consumer.es_version < 300 } else { consumer.version < 420 }) {
        return Err(LinkError::new(format!("'{}' is declared invariant in only one of two stages", inp.name)));
    }
    // Only explicitly declared qualifiers are compared (an unqualified integer output feeds a flat input).
    let nonempty = |q: &Option<String>| q.as_deref().is_some_and(|s| !s.is_empty());
    if !es && consumer.version < 440 && nonempty(&out.aux_qual) && nonempty(&inp.aux_qual) && oi != ii {
        return Err(LinkError::new(format!("'{}' is declared with different interpolation qualifiers in different stages", inp.name)));
    }
    // ESSL 3.00 section 4.3.9: matching outputs and inputs have the same interpolation qualifier (none means smooth).
    let interp = |q: &str| if q == "flat" || q == "noperspective" { q.to_string() } else { "smooth".to_string() };
    // (ESSL 3.10+: also between vertex processing stages, KHR-GLES31 geometry_shader.linking.vs_gs_variable_qualifier_mismatch.)
    if es && (consumer.es_version == 300 || consumer.stage != ShaderStage::Fragment) && interp(oi) != interp(ii) {
        return Err(LinkError::new(format!("'{}' is declared with different interpolation qualifiers in different stages", inp.name)));
    }
    Ok(())
}

/// The precisions of the (nested) structure members of a type (ESSL: separate programs match them exactly).
pub fn struct_precisions(t: &GType) -> String {
    match t {
        GType::Array(of, _) => struct_precisions(of),
        GType::Struct(s) => s.fields.iter().map(|f| format!("{}({})", f.precision.as_deref().unwrap_or(""), struct_precisions(&f.ty))).collect::<Vec<_>>().join(","),
        _ => String::new(),
    }
}

/// The output of the previous stage feeding input `inp`: the output at its explicit location, else the one of the
/// same name. `separate` (the stages are different programs of a pipeline): unmatched inputs without explicit
/// locations rendezvous with the output of the same implicit location (declaration order), as Mesa assigns them.
/// (geometry.ts)
pub fn match_producer(outputs: &[InterfaceVarRef], inputs: &[InterfaceVarRef], inp: &InterfaceVarRef, separate: bool) -> Option<InterfaceVarRef> {
    let i = inp.borrow();
    if let Some(loc) = i.location {
        let by_loc = outputs.iter().find(|o| {
            let o = o.borrow();
            o.location == Some(loc) && o.patch == i.patch && !o.name.starts_with("gl_")
        });
        if let Some(o) = by_loc {
            return Some(o.clone());
        }
    }
    let by_name = outputs.iter().find(|o| o.borrow().name == i.name);
    if by_name.is_some() || !separate || i.location.is_some() || i.name.contains('.') {
        return by_name.cloned();
    }
    let implicit = |list: &[InterfaceVarRef]| -> Vec<(InterfaceVarRef, i64)> {
        let mut m = Vec::new();
        let mut loc = 0;
        for v in list {
            let b = v.borrow();
            if b.location.is_some() || b.patch || b.hidden || b.legacy || b.name.starts_with("gl_") || b.name.contains('.') {
                continue;
            }
            m.push((v.clone(), loc));
            loc += location_count(&b.ty);
        }
        m
    };
    let want = implicit(inputs).into_iter().find(|(v, _)| Rc::ptr_eq(v, inp)).map(|(_, l)| l)?;
    for (o, loc) in implicit(outputs) {
        if loc == want && io_type_equals(&o.borrow().ty, &i.ty) {
            return Some(o);
        }
    }
    None
}

/// Match vertex outputs with fragment inputs (by explicit location, else by name). `lenient`: programs of a
/// desktop pipeline, where mismatched qualifiers leave the inputs undefined instead of failing (GL 4.6 section
/// 7.4.1): the fragment shader's qualifiers apply. (`lenient` and `separable` default to false in the TS.)
pub fn match_varyings(vs: &TranslatedStage, fs: &TranslatedStage, lenient: bool, separable: bool) -> Result<VaryingAssignment, LinkError> {
    check_interface_blocks(&vs.outputs, &fs.inputs)?;
    let mut locations: IndexMap<String, i64> = IndexMap::new();
    let mut outputs: IndexMap<String, i64> = IndexMap::new();
    let mut producer_of: IndexMap<String, InterfaceVarRef> = IndexMap::new();
    let mut out_by_name: IndexMap<String, InterfaceVarRef> = IndexMap::new();
    for o in &vs.outputs {
        out_by_name.insert(o.borrow().name.clone(), o.clone());
    }
    let mut out_by_loc: IndexMap<i64, InterfaceVarRef> = IndexMap::new();
    for o in &vs.outputs {
        if let Some(l) = o.borrow().location {
            out_by_loc.insert(l, o.clone());
        }
    }
    let mut pending: Vec<InterfaceVarRef> = Vec::new();
    let mut used: IndexSet<i64> = IndexSet::new();
    let fs_es = fs.es_version != 0;
    for inp_ref in &fs.inputs {
        let inp = inp_ref.borrow();
        let out: Option<InterfaceVarRef> = match inp.location {
            Some(l) => out_by_loc.get(&l).or_else(|| out_by_name.get(&inp.name)).cloned(),
            None => out_by_name.get(&inp.name).cloned(),
        };
        // Legacy varyings not written read zero; other inputs only need a producer when statically used.
        // (Separate OpenGL ES programs: every input needs an output, ES 3.2 section 7.4.1.)
        if out.is_none() && !unmatched_input_error(&inp, fs_es) && !(separable && fs_es && !inp.legacy && !inp.name.starts_with("gl_")) {
            continue;
        }
        let Some(out_ref) = out else {
            return Err(LinkError::new(format!("fragment shader input '{}' is not written by the vertex shader", inp.name)));
        };
        let out = out_ref.borrow();
        // GLSL 1.10 / 1.20 section 4.3.6: a varying the fragment shader reads must be written by the vertex shader.
        if inp.referenced && !out.written && !out.legacy && !inp.legacy && vs.stage == ShaderStage::Vertex && vs.version <= 120 && fs.version <= 120 && vs.es_version == 0 {
            return Err(LinkError::new(format!("varying '{}' is read by the fragment shader but not written by the vertex shader", inp.name)));
        }
        if !io_type_equals(&out.ty, &inp.ty) {
            return Err(LinkError::new(format!("type mismatch for varying '{}': {} vs {}", inp.name, type_name(&out.ty), type_name(&inp.ty))));
        }
        // GLSL 4.60 section 4.4.1: an input with an explicit location matches the output at that location only.
        if let (Some(il), Some(ol)) = (inp.location, out.location) {
            if ol != il {
                return Err(LinkError::new(format!("fragment shader input '{}' (location {}) does not match the output at location {}", inp.name, il, ol)));
            }
        }
        check_group_match(&out, &inp)?;
        if !lenient {
            check_io_qualifiers(&out, &inp, fs)?;
        }
        if separable && fs_es && !out.legacy && !inp.legacy {
            // OpenGL ES 3.2 section 7.4.1: the interfaces of separate programs match exactly: interpolation qualifiers
            // and structure type names too.
            let interp = |v: &InterfaceVar| {
                let q = v.aux_qual.as_deref().unwrap_or("smooth").split(' ').next().unwrap_or("").to_string();
                if q == "flat" || q == "noperspective" { q } else { "smooth".to_string() }
            };
            if interp(&out) != interp(&inp) {
                return Err(LinkError::new(format!("'{}' is declared with different interpolation qualifiers in different programs", inp.name)));
            }
            if type_name(&out.ty) != type_name(&inp.ty) {
                return Err(LinkError::new(format!("'{}' is declared with different types in different programs", inp.name)));
            }
            if let (Some(a), Some(b)) = (&out.precision, &inp.precision) {
                if !a.is_empty() && !b.is_empty() && a != b {
                    return Err(LinkError::new(format!("'{}' is declared with different precisions in different programs", inp.name)));
                }
            }
            if struct_precisions(&out.ty) != struct_precisions(&inp.ty) {
                return Err(LinkError::new(format!("'{}' is declared with structure members of different precisions in different programs", inp.name)));
            }
            if out.location.is_none() != inp.location.is_none() {
                return Err(LinkError::new(format!("'{}' has an explicit location in only one of two programs", inp.name)));
            }
        }
        // GLSL 1.10-1.20: a varying the fragment shader reads must be written by the vertex shader.
        if fs.es_version == 0 && fs.version < 130 && inp.referenced && !out.referenced && !out.legacy {
            return Err(LinkError::new(format!("varying '{}' is read by the fragment shader but not written by the vertex shader", inp.name)));
        }
        // ARB_gpu_shader5: only vertex stream 0 is rasterized.
        if out.stream.unwrap_or(0) != 0 {
            return Err(LinkError::new(format!("fragment shader input '{}' is a geometry shader output of vertex stream {}", inp.name, out.stream.unwrap_or(0))));
        }
        producer_of.insert(inp.name.clone(), out_ref.clone());
        let loc = inp.location.or(out.location);
        if let Some(loc) = loc {
            locations.insert(inp.name.clone(), loc);
            for i in 0..location_count(&inp.ty) {
                used.insert(loc + i);
            }
        } else {
            pending.push(inp_ref.clone());
        }
    }
    let mut next = 0i64;
    for inp in &pending {
        let inp = inp.borrow();
        let n = location_count(&inp.ty);
        while (0..n).any(|i| used.contains(&(next + i))) {
            next += 1;
        }
        locations.insert(inp.name.clone(), next);
        for i in 0..n {
            used.insert(next + i);
        }
        next += n;
    }
    if separable && fs_es && vs.es_version != 0 {
        // OpenGL ES 3.2 section 7.4.1: between separate programs, every output needs a matching input as well.
        for o in &vs.outputs {
            let b = o.borrow();
            if b.legacy || b.hidden || b.name.starts_with("gl_") || producer_of.values().any(|p| Rc::ptr_eq(p, o)) || b.stream.unwrap_or(0) != 0 {
                continue;
            }
            return Err(LinkError::new(format!("output '{}' has no matching input in the next program", b.name)));
        }
    }
    for (name, loc) in &locations {
        if let Some(p) = producer_of.get(name) {
            outputs.insert(p.borrow().name.clone(), *loc);
        }
    }
    let producers: IndexMap<String, String> = producer_of.iter().map(|(n, o)| (n.clone(), o.borrow().name.clone())).collect();
    let mut res = VaryingAssignment { locations, outputs, producers: Some(producers), consumers: None, packed: None };
    // Producer outputs take the interpolation of the inputs they feed (WebGPU requires equal interpolation).
    if lenient {
        let mut consumers: IndexMap<String, InterfaceVarRef> = IndexMap::new();
        for inp in &fs.inputs {
            let i = inp.borrow();
            if let Some(o) = producer_of.get(&i.name) {
                let o = o.borrow();
                if !o.legacy && !i.legacy && o.interpolation != i.interpolation {
                    consumers.insert(o.name.clone(), inp.clone());
                }
            }
        }
        if !consumers.is_empty() {
            res.consumers = Some(consumers);
        }
    }
    // GL_MAX_FRAGMENT_INPUT_COMPONENTS (draws pack and spill what does not fit the inter-stage variables).
    let comps = varying_component_count(&res, fs);
    let limit = 128.max(max_varying_locations() * 4);
    if comps > limit {
        return Err(LinkError::new(format!("the varyings need {comps} components (at most {limit})")));
    }
    Ok(res)
}
