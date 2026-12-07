//! Translator: location limits and ARB_enhanced_layouts location grouping. Ports `checkLocationLimits`,
//! `groupLocations`, `groupList` and `locationGroup` of `src/glsl/translator/unit.ts`.
#![allow(dead_code)] // some methods are only called from stubs of other files until the port is merged
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::LazyLock;

use indexmap::{IndexMap, IndexSet};
use regex::Regex;

use crate::error::{CompileError, Result};
use crate::types::{
    is64_kind, scalar_kind, type_name, vec, wgsl_scalar, GType, ScalarKind,
};

use super::base::Translator;
use super::stage_types::{
    InterfaceVar, InterfaceVarRef, IoReflect, ShaderStage,
};
use super::symbols::Dir;
use super::util::{
    array_leaf, attrib_location_count, location_count, location_leaves,
};

static RE_ATOMIC_OP: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^atomic(Add|Min|Max|And|Or|Xor|Exchange|CompSwap)$").unwrap());
static RE_IMAGE_LOAD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(image(Load|Size|Samples)|sparseImageLoadARB)$").unwrap());
static RE_NOISE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^noise[1-4]$").unwrap());

/// `GLSL ... vertices` of the input primitive layouts of a geometry shader.
fn gs_input_verts(name: &str) -> Option<i64> {
    Some(match name {
        "points" => 1,
        "lines" => 2,
        "lines_adjacency" => 4,
        "triangles" => 3,
        "triangles_adjacency" => 6,
        _ => return None,
    })
}

/// A member of a location group placed at a location (`place` of `locationGroup`).
struct Placed {
    acc: String,
    comp: i64,
    n: i64,
    cast: bool,
}

impl Translator {
    /// Explicit locations of inputs and outputs must fit the stage's limits (GLSL 4.60 section 4.4.1: input / output
    /// components of the stage, vertex attributes, draw buffers for fragment outputs): a link error.
    pub(crate) fn check_location_limits(&mut self) -> Result<()> {
        // `None`: unlimited (Infinity).
        let limit = |s: &Translator, dir: Dir, patch: bool| -> Option<i64> {
            let c = |n: &str| s.builtin_constant(n);
            if patch {
                return Some(c("gl_MaxTessPatchComponents").div_euclid(4));
            }
            match s.stage {
                ShaderStage::Vertex => Some(if dir == Dir::In { c("gl_MaxVertexAttribs") } else { c("gl_MaxVertexOutputComponents").div_euclid(4) }),
                ShaderStage::TessControl => Some(
                    c(if dir == Dir::In { "gl_MaxTessControlInputComponents" } else { "gl_MaxTessControlOutputComponents" }).div_euclid(4),
                ),
                ShaderStage::TessEvaluation => Some(
                    c(if dir == Dir::In { "gl_MaxTessEvaluationInputComponents" } else { "gl_MaxTessEvaluationOutputComponents" })
                        .div_euclid(4),
                ),
                ShaderStage::Geometry => Some(
                    c(if dir == Dir::In { "gl_MaxGeometryInputComponents" } else { "gl_MaxGeometryOutputComponents" }).div_euclid(4),
                ),
                ShaderStage::Fragment => Some(if dir == Dir::In { c("gl_MaxFragmentInputComponents").div_euclid(4) } else { c("gl_MaxDrawBuffers") }),
                _ => None,
            }
        };
        for (dir, list) in [(Dir::In, self.inputs.clone()), (Dir::Out, self.outputs.clone())] {
            for v in &list {
                let v = v.borrow();
                let Some(location) = v.location else { continue };
                if v.hidden || v.legacy || v.builtin_slot.is_some() || v.name.starts_with("gl_") {
                    continue;
                }
                let n = if self.stage == ShaderStage::Vertex && dir == Dir::In { attrib_location_count(&v.ty) } else { location_count(&v.ty) };
                let Some(max) = limit(self, dir, v.patch) else { continue };
                if max == 0 {
                    continue;
                }
                // A link error (ARB_explicit_attrib_location issue 1): recorded for the linker.
                if location + n > max && !self.location_limit_error.as_ref().is_some_and(|e| !e.is_empty()) {
                    self.location_limit_error = Some(format!(
                        "'{}': layout(location = {location}) exceeds the {} locations of the {} shader ({max})",
                        v.name,
                        if dir == Dir::In { "input" } else { "output" },
                        self.stage.as_str()
                    ));
                }
            }
        }
        Ok(())
    }

    /// ARB_enhanced_layouts location aliasing (GLSL 4.60 section 4.4.1): variables sharing a location (with
    /// layout(component)) become one inter-stage variable per group of overlapping locations, `_wloc<L>` (a vec4 of
    /// their scalar type, or a dvec2 for doubles; an array of them for several locations). Outputs read their
    /// members' private variables (an expression accessor); inputs are copied to the members at the start of main.
    /// Both sides of an interface group the same declarations the same way, so they match by name and location.
    /// Vertex shader inputs are not grouped (aliased attributes read the same vertex attribute).
    pub(crate) fn group_locations(&mut self) -> Result<Option<IoReflect>> {
        if self.stage == ShaderStage::Compute {
            return Ok(None);
        }
        let cur_in = self.inputs.clone();
        let inputs = if self.stage == ShaderStage::Vertex { cur_in.clone() } else { self.group_list(Dir::In, &cur_in)? };
        let cur_out = self.outputs.clone();
        let outputs = self.group_list(Dir::Out, &cur_out)?;
        let same = |a: &[InterfaceVarRef], b: &[InterfaceVarRef]| a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| Rc::ptr_eq(x, y));
        if same(&inputs, &self.inputs) && same(&outputs, &self.outputs) {
            return Ok(None);
        }
        let reflect = IoReflect { inputs: std::mem::take(&mut self.inputs), outputs: std::mem::take(&mut self.outputs) };
        self.inputs = inputs;
        self.outputs = outputs;
        Ok(Some(reflect))
    }

    pub(crate) fn group_list(&mut self, dir: Dir, list: &[InterfaceVarRef]) -> Result<Vec<InterfaceVarRef>> {
        let groupable = |v: &InterfaceVarRef| {
            let v = v.borrow();
            v.location.is_some()
                && !v.hidden
                && !v.legacy
                && v.builtin_slot.is_none()
                && !v.name.starts_with("gl_")
                && matches!(array_leaf(&v.ty), GType::Scalar(_) | GType::Vector(..) | GType::Matrix(_))
        };
        let cands: Vec<InterfaceVarRef> = list.iter().filter(|v| groupable(v)).cloned().collect();
        if !cands.iter().any(|v| v.borrow().component.is_some_and(|c| c != 0)) && cands.len() < 2 {
            return Ok(list.to_vec());
        }
        // Union of the candidates by shared (space, location).
        let mut parent: Vec<usize> = (0..cands.len()).collect();
        fn find(parent: &mut Vec<usize>, i: usize) -> usize {
            if parent[i] == i {
                i
            } else {
                let r = find(parent, parent[i]);
                parent[i] = r;
                r
            }
        }
        let mut owner: HashMap<String, usize> = HashMap::new();
        for (i, v) in cands.iter().enumerate() {
            let vb = v.borrow();
            let space = format!("{}{}", if vb.patch { "p" } else { "v" }, vb.index.unwrap_or(0));
            for k in 0..location_count(&vb.ty) {
                let key = format!("{space}|{}", vb.location.unwrap_or(0) + k);
                match owner.get(&key).copied() {
                    None => {
                        owner.insert(key, i);
                    }
                    Some(o) => {
                        let ri = find(&mut parent, i);
                        let ro = find(&mut parent, o);
                        parent[ri] = ro;
                    }
                }
            }
        }
        let mut groups: IndexMap<usize, Vec<InterfaceVarRef>> = IndexMap::new();
        for (i, v) in cands.iter().enumerate() {
            let r = find(&mut parent, i);
            groups.entry(r).or_default().push(v.clone());
        }
        let mut replaced: HashMap<usize, Option<InterfaceVarRef>> = HashMap::new();
        for members in groups.values() {
            if members.len() < 2 && !members[0].borrow().component.is_some_and(|c| c != 0) {
                continue;
            }
            let Some(g) = self.location_group(dir, members)? else { continue };
            for (i, m) in members.iter().enumerate() {
                replaced.insert(Rc::as_ptr(m) as usize, if i == 0 { Some(g.clone()) } else { None });
            }
        }
        if replaced.is_empty() {
            return Ok(list.to_vec());
        }
        let mut out: Vec<InterfaceVarRef> = Vec::new();
        for v in list {
            match replaced.get(&(Rc::as_ptr(v) as usize)) {
                None => out.push(v.clone()),
                Some(Some(r)) => out.push(r.clone()),
                Some(None) => {}
            }
        }
        Ok(out)
    }

    /// The location group of `members` (see groupLocations), or null when they cannot share locations (the linker reports it).
    pub(crate) fn location_group(&mut self, dir: Dir, members: &[InterfaceVarRef]) -> Result<Option<InterfaceVarRef>> {
        fn kind_of(t: &GType) -> ScalarKind {
            let l = array_leaf(t);
            match &l {
                GType::Matrix(m) => {
                    if m.d {
                        ScalarKind::Double
                    } else {
                        ScalarKind::Float
                    }
                }
                other => scalar_kind(other).unwrap_or(ScalarKind::Float),
            }
        }
        // int and uint may share a location (the same numerical type, GLSL 4.60 section 4.4.1): stored as uint bits.
        fn cls(k: ScalarKind) -> ScalarKind {
            if k == ScalarKind::Uint {
                ScalarKind::Int
            } else if is64_kind(Some(k)) {
                ScalarKind::Double
            } else {
                k
            }
        }
        let ms: Vec<InterfaceVar> = members.iter().map(|m| m.borrow().clone()).collect();
        let kind: ScalarKind = if ms.iter().any(|m| kind_of(&m.ty) == ScalarKind::Uint) { ScalarKind::Uint } else { kind_of(&ms[0].ty) };
        let m0 = &ms[0];
        for m in &ms {
            if cls(kind_of(&m.ty)) != cls(kind) || m.per_vertex != m0.per_vertex || m.stream.unwrap_or(0) != m0.stream.unwrap_or(0) {
                return Ok(None);
            }
            if dir == Dir::In && (m.interpolation != m0.interpolation || m.sampling != m0.sampling) {
                return Ok(None);
            }
        }
        // Overlapping components are a link error (reported by the linker on the declared variables).
        let mut used: IndexSet<String> = IndexSet::new();
        for m in &ms {
            for leaf in location_leaves(&m.ty, &m.accessor) {
                for i in 0..leaf.n {
                    let comp = leaf.comp + m.component.unwrap_or(0) + i;
                    let key = format!("{}|{comp}", m.location.unwrap_or(0) + leaf.loc);
                    if used.contains(&key) || comp > 3 {
                        return Ok(None);
                    }
                    used.insert(key);
                }
            }
        }
        let first = ms.iter().map(|m| m.location.unwrap_or(0)).min().unwrap_or(0);
        let end = ms.iter().map(|m| m.location.unwrap_or(0) + location_count(&m.ty)).max().unwrap_or(0);
        let n = end - first;
        let dbl = is64_kind(Some(kind));
        let loc_t: GType = if dbl { vec(kind, 2) } else { vec(kind, 4) };
        let ty: GType = if n == 1 { loc_t.clone() } else { GType::array(loc_t.clone(), n) };
        let ws = wgsl_scalar(kind);
        // Per location: the member leaves placed there (first component, component count).
        let mut place: Vec<Vec<Placed>> = (0..n.max(0)).map(|_| Vec::new()).collect();
        for m in &ms {
            let cast = kind_of(&m.ty) != kind;
            for leaf in location_leaves(&m.ty, &m.accessor) {
                let idx = m.location.unwrap_or(0) - first + leaf.loc;
                let Some(slot) = usize::try_from(idx).ok().and_then(|i| place.get_mut(i)) else {
                    return Err(CompileError::internal("Cannot read properties of undefined (reading 'push')"));
                };
                slot.push(Placed { acc: leaf.acc.clone(), comp: leaf.comp + m.component.unwrap_or(0), n: leaf.n, cast });
            }
        }
        let zero = if dbl {
            "vec2<u32>(0u, 0u)".to_string()
        } else if ws == "f32" {
            "0.0f".to_string()
        } else if ws == "i32" {
            "0i".to_string()
        } else {
            "0u".to_string()
        };
        let loc_value = |l: usize| -> String {
            if dbl {
                let mut slots: Vec<String> = vec![zero.clone(), zero.clone()];
                for p in &place[l] {
                    let si = (p.comp >> 1) as usize;
                    while slots.len() <= si {
                        slots.push(String::new());
                    }
                    slots[si] = p.acc.clone();
                }
                return format!("array<vec2<u32>, 2>({})", slots.join(", "));
            }
            let mut cs: Vec<String> = vec![zero.clone(); 4];
            for p in &place[l] {
                for i in 0..p.n {
                    let x = if p.n == 1 { p.acc.clone() } else { format!("{}.{}", p.acc, ['x', 'y', 'z', 'w'][i as usize]) };
                    let ci = (p.comp + i) as usize;
                    while cs.len() <= ci {
                        cs.push(String::new());
                    }
                    cs[ci] = if p.cast { format!("bitcast<u32>({x})") } else { x };
                }
            }
            format!("vec4<{ws}>({})", cs.join(", "))
        };
        let name = format!(
            "_wloc{}{first}{}",
            if m0.patch { "p" } else { "" },
            match m0.index {
                Some(i) if i != 0 => format!("_{i}"),
                _ => String::new(),
            }
        );
        let mut base = InterfaceVar::new(name.clone(), ty.clone(), Some(first), "", m0.interpolation);
        base.hidden = true;
        if m0.sampling.as_ref().is_some_and(|s| !s.is_empty()) {
            base.sampling = m0.sampling.clone();
        }
        base.index = m0.index;
        base.per_vertex = m0.per_vertex;
        base.patch = m0.patch;
        base.stream = m0.stream;
        base.vertex_count = m0.vertex_count;
        base.referenced = ms.iter().any(|m| m.referenced);
        base.interpolation_explicit = ms.iter().any(|m| m.interpolation_explicit);
        base.group_members = Some(
            ms.iter()
                .map(|m| format!("{}:{}:{}", m.location.unwrap_or(0) - first, m.component.unwrap_or(0), type_name(&m.ty)))
                .collect(),
        );
        if dir == Dir::Out {
            let vals: Vec<String> = (0..n.max(0) as usize).map(&loc_value).collect();
            base.accessor = if n == 1 {
                vals[0].clone()
            } else {
                format!("array<{}, {n}>({})", self.wgsl_type(&loc_t)?, vals.join(", "))
            };
            return Ok(Some(base.into_ref()));
        }
        // Input: a private variable written by the entry point, copied to the members at the start of main.
        let code = self.fresh(&name);
        let per_vertex = m0.per_vertex;
        let count = m0.vertex_count.unwrap_or(0);
        let decl_ty = if per_vertex { GType::array(ty.clone(), count) } else { ty.clone() };
        self.globals.push(format!("var<private> {code}: {};", self.wgsl_type(&decl_ty)?));
        base.accessor = if per_vertex { format!("{code}[$k]") } else { code.clone() };
        let mut copy: Vec<String> = Vec::new();
        for l in 0..n.max(0) as usize {
            let g = if n == 1 { base.accessor.clone() } else { format!("{}[{l}]", base.accessor) };
            for p in &place[l] {
                let x = if dbl {
                    format!("{g}[{}]", p.comp >> 1)
                } else {
                    format!("{g}.{}", &"xyzw"[p.comp as usize..(p.comp + p.n) as usize])
                };
                copy.push(format!(
                    "{} = {};",
                    p.acc,
                    if p.cast {
                        format!("bitcast<{}>({x})", if p.n == 1 { "i32".to_string() } else { format!("vec{}<i32>", p.n) })
                    } else {
                        x
                    }
                ));
            }
        }
        if per_vertex {
            let k = self.fresh("_wgk");
            let mut items: Vec<String> = vec![format!("for (var {k} = 0; {k} < {count}; {k}++) {{")];
            items.extend(copy.iter().map(|c| format!("  {}", c.split("$k").collect::<Vec<_>>().join(&k))));
            items.push("}".to_string());
            self.prologue.splice(0..0, items);
        } else {
            self.prologue.splice(0..0, copy);
        }
        Ok(Some(base.into_ref()))
    }
}
