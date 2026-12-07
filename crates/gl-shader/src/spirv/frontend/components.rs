//! Location components (Component decoration) planning and access. Ports `src/spirv/frontend/components.ts`.
use std::rc::Rc;

use crate::spirv::spirv::{Decoration, StorageClass as SC};
use crate::linker::io::gl_type_enum;
use crate::translator::stage_types::{InterfaceVar, InterpolationKind, ShaderStage, XfbItem, XfbVarying};
use crate::translator::symbols::EV;
use crate::types::{vec, GType, ScalarKind};

use super::base::SpirvFrontend;
use super::ir::*;
use super::memory::CslIdx;

struct CVar {
    g: Global,
    dir: String,
    loc: i64,
    count: i64,
    slots: i64,
    comp: i64,
    n: i64,
    kind: Option<ScalarKind>,
    per_vertex: i64,
}

struct Group {
    dir: String,
    lo: i64,
    hi: i64,
    vars: Vec<usize>,
}

fn overlaps(a: &CVar, lo: i64, hi: i64) -> bool {
    a.loc < hi && lo < a.loc + a.count
}

impl SpirvFrontend {
    // -- location components (Component decoration) ---------------------------------------------------------

    /// Interface variables sharing locations through Component decorations are stored in one WGSL variable
    /// per group of locations (array<vec4<T>, K>, per-vertex: array<array<vec4<T>, K>, V>); each location is one
    /// interface variable and each SPIR-V variable a component slice of it.
    pub(crate) fn plan_components(&mut self, vars: &[Global]) -> R<()> {
        let st = self.stage;
        let mut list: Vec<CVar> = Vec::new();
        // Interface blocks with members that share locations are stored as loose variables, one for each member.
        let mut expanded: Vec<Global> = Vec::with_capacity(vars.len());
        let mut split_ids: std::collections::HashSet<u32> = std::collections::HashSet::new();
        for g in vars {
            let before = expanded.len();
            if self.split_block(g, &mut expanded)? {
                split_ids.extend(expanded[before..].iter().map(|m| m.id));
            } else {
                expanded.push(g.clone());
            }
        }
        for g in &expanded {
            if g.sc != SC::Input && g.sc != SC::Output {
                continue;
            }
            if self.deco(g.id, Decoration::BuiltIn).is_some() {
                continue;
            }
            let Some(loc) = self.deco0(g.id, Decoration::Location) else { continue };
            let dir = if g.sc == SC::Input { "in" } else { "out" };
            let patch = self.deco(g.id, Decoration::Patch).is_some();
            // (The second source of a dual-source blend, Index 1, has locations of its own: its components are grouped apart.)
            let index = if g.sc == SC::Output { self.deco0(g.id, Decoration::Index).unwrap_or(0) } else { 0 };
            let pv = !patch && ((st == ShaderStage::Geometry && dir == "in") || st == ShaderStage::TessControl || (st == ShaderStage::TessEvaluation && dir == "in"));
            let mut ty = g.pointee;
            let mut per_vertex = 0i64;
            if pv {
                let SType::Array { elem, len } = self.t(ty)? else { continue };
                per_vertex = len;
                ty = elem;
            }
            let mut t = self.t(ty)?;
            let mut count = 1i64;
            let mut elem_type = ty;
            if let SType::Array { elem, len } = t {
                count = len;
                elem_type = elem;
                t = self.t(elem_type)?;
            }
            if !matches!(t, SType::Int { .. } | SType::Float { .. } | SType::Vector { .. }) {
                continue;
            }
            let kind = self.rk(elem_type);
            let n = self.comp_count(elem_type)?;
            let comp = self.deco0(g.id, Decoration::Component).unwrap_or(0) as i64;
            // Locations per element: dvec3 / dvec4 (or a double vector starting at component 2) take two.
            let slots = if kind == Some(ScalarKind::Double) && comp as f64 / 2.0 + n as f64 > 2.0 { 2 } else { 1 };
            list.push(CVar {
                g: g.clone(),
                dir: format!("{dir}{}{}", if patch { "p" } else { "" }, if index != 0 { format!("i{index}") } else { String::new() }),
                loc: loc as i64,
                count: count * slots,
                slots,
                comp,
                n,
                kind,
                per_vertex,
            });
        }
        let with_comp: Vec<usize> = (0..list.len()).filter(|i| self.deco(list[*i].g.id, Decoration::Component).is_some() || split_ids.contains(&list[*i].g.id)).collect();
        if with_comp.is_empty() {
            return Ok(());
        }
        // Groups: location ranges connected through overlapping variables, seeded by the Component ones.
        let mut groups: Vec<Group> = Vec::new();
        for &vi in &with_comp {
            let v = &list[vi];
            let gi = match groups.iter().position(|x| x.dir == v.dir && overlaps(v, x.lo, x.hi)) {
                Some(i) => i,
                None => {
                    groups.push(Group { dir: v.dir.clone(), lo: v.loc, hi: v.loc + v.count, vars: Vec::new() });
                    groups.len() - 1
                }
            };
            let grp = &mut groups[gi];
            let mut changed = true;
            while changed {
                changed = false;
                for (oi, o) in list.iter().enumerate() {
                    if o.dir != grp.dir || grp.vars.contains(&oi) || !overlaps(o, grp.lo, grp.hi) {
                        continue;
                    }
                    grp.vars.push(oi);
                    grp.lo = grp.lo.min(o.loc);
                    grp.hi = grp.hi.max(o.loc + o.count);
                    changed = true;
                }
            }
        }
        for grp in &groups {
            let kind0 = list[grp.vars[0]].kind;
            if grp.vars.iter().any(|i| list[*i].kind != kind0) {
                return fail("variables sharing a location must have the same component type");
            }
            let Some(kind) = kind0 else { return Err(crate::error::CompileError::internal("Invalid vector size")) };
            let pv = list[grp.vars[0]].per_vertex;
            if grp.vars.iter().any(|i| list[*i].per_vertex != pv) {
                return fail("per-vertex variables sharing a location must have the same size");
            }
            let k_count = grp.hi - grp.lo;
            let dir = if grp.dir.starts_with("in") { "in" } else { "out" };
            let patch = grp.dir.contains('p');
            let index = grp.dir.split_once('i').map(|(_, i)| i.parse::<i64>().unwrap_or(0)).filter(|_| dir == "out");
            let slot_t = if kind == ScalarKind::Double {
                "array<vec2<u32>, 2>".to_string()
            } else {
                format!("vec4<{}>", if kind == ScalarKind::Float { "f32" } else if kind == ScalarKind::Int { "i32" } else { "u32" })
            };
            let slot_g: GType = if kind == ScalarKind::Double { vec(ScalarKind::Double, 2) } else { vec(kind, 4) };
            let name = format!("spv_cg_{dir}{}{}{}", if patch { "p" } else { "" }, grp.lo, index.map_or(String::new(), |i| format!("_i{i}")));
            let space = if self.stage == ShaderStage::TessControl && dir == "out" { "workgroup" } else { "private" };
            self.global_decls.push(format!(
                "var<{space}> {name}: {};",
                if pv != 0 { format!("array<array<{slot_t}, {k_count}>, {pv}>") } else { format!("array<{slot_t}, {k_count}>") }
            ));
            let first = list[grp.vars[0]].g.id;
            let flat = self.deco(first, Decoration::Flat).is_some() || kind != ScalarKind::Float;
            let interp = if flat {
                InterpolationKind::Flat
            } else if self.deco(first, Decoration::NoPerspective).is_some() {
                InterpolationKind::Linear
            } else {
                InterpolationKind::Perspective
            };
            let sampling = if flat {
                None
            } else if self.deco(first, Decoration::Sample).is_some() {
                Some("sample".to_string())
            } else if self.deco(first, Decoration::Centroid).is_some() {
                Some("centroid".to_string())
            } else {
                None
            };
            let stream = self.deco0(first, Decoration::Stream).unwrap_or(0) as i64;
            for i in 0..k_count {
                let mut v = InterfaceVar::new(
                    format!("{}{}", if patch { "spv_patch" } else { "spv_loc" }, grp.lo + i),
                    slot_g.clone(),
                    Some(grp.lo + i),
                    format!("{name}{}[{i}]", if pv != 0 { "[$k]" } else { "" }),
                    interp,
                );
                v.sampling = sampling.clone();
                v.per_vertex = pv != 0;
                v.patch = patch;
                v.index = index;
                if self.stage == ShaderStage::Geometry && dir == "out" {
                    v.stream = Some(stream);
                }
                if dir == "in" { self.inputs.push(v.into_ref()) } else { self.outputs.push(v.into_ref()) }
            }
            for &vi in &grp.vars {
                let v = &list[vi];
                // Components of one element (doubles: two per slot; a dvec3 / dvec4 continues in the next slot).
                let per = if kind == ScalarKind::Double { 2.0 } else { 4.0 };
                let c0 = if kind == ScalarKind::Double { v.comp as f64 / 2.0 } else { v.comp as f64 };
                // (The overflow check precedes the allocation: a hostile component count must not allocate; the TS throws a
                // RangeError for counts past 2^32 - 1 and fails the same check otherwise.)
                if kind != ScalarKind::Double && c0 + v.n as f64 > 4.0 {
                    return fail("location component overflow");
                }
                if v.n > (1 << 24) {
                    return Err(crate::error::CompileError::internal("Invalid array length"));
                }
                let parts: Vec<CslArrPart> = (0..v.n)
                    .map(|i| {
                        let x = c0 + i as f64;
                        CslArrPart { ds: (x / per).floor(), c: x % per }
                    })
                    .collect();
                if kind != ScalarKind::Double && c0 + v.n as f64 > 4.0 {
                    return fail("location component overflow");
                }
                let vt_id = if pv != 0 {
                    match self.t(v.g.pointee)? {
                        SType::Array { elem, .. } => elem,
                        _ => return Err(crate::error::CompileError::internal("Cannot read properties of undefined (reading 'elem')")),
                    }
                } else {
                    v.g.pointee
                };
                let var_type = self.t(vt_id)?;
                let elem_rep: RepRef = Rc::new(Rep::CslArr {
                    off: v.loc - grp.lo,
                    len: if matches!(var_type, SType::Array { .. }) { v.count } else { 0 },
                    per: v.slots,
                    parts,
                });
                let rep: RepRef = if pv != 0 {
                    Rc::new(Rep::Arr { elem: elem_rep, wrap: false, wgsl: String::new(), elem_type: 0, len: pv })
                } else {
                    elem_rep
                };
                let mut p = Ptr::reference(name.clone(), rep, v.g.pointee);
                p.readonly = dir == "in";
                self.component_ptrs.insert(v.g.id, p);
            }
        }
        Ok(())
    }

    /// The next id for something the module does not have (a variable or a type made up here).
    fn synth_id(&mut self) -> u32 {
        if self.synth_next == 0 {
            let top = [
                self.types.keys().max(),
                self.globals.keys().max(),
                self.consts.keys().max(),
                self.decos.keys().max(),
                self.result_types.keys().max(),
                self.functions.keys().max(),
            ]
            .into_iter()
            .flatten()
            .max()
            .copied()
            .unwrap_or(0);
            self.synth_next = top + 1;
        }
        self.synth_next += 1;
        self.synth_next - 1
    }

    /// An interface block (a per-vertex array of them, in the stages that have those) with a member decorated Component:
    /// the members share locations, so each is made a loose variable (decorated as the member and the block variable are)
    /// pushed on `out`, and the block variable is remembered as split. `false` when the block is not of that kind (or
    /// holds a member the location groups do not store).
    fn split_block(&mut self, g: &Global, out: &mut Vec<Global>) -> R<bool> {
        if (g.sc != SC::Input && g.sc != SC::Output) || self.deco(g.id, Decoration::BuiltIn).is_some() {
            return Ok(false);
        }
        let st = self.stage;
        let dir_in = g.sc == SC::Input;
        let (blk, array) = match self.t(g.pointee)? {
            SType::Struct { .. } => (g.pointee, None),
            SType::Array { elem, len } if matches!(self.t(elem)?, SType::Struct { .. }) => (elem, Some(len)),
            _ => return Ok(false),
        };
        let SType::Struct { members } = self.t(blk)? else { return Ok(false) };
        if self.deco(blk, Decoration::Block).is_none() || !(0..members.len()).any(|i| self.member_deco(blk, i, Decoration::Component).is_some()) {
            return Ok(false);
        }
        let patch = self.deco(g.id, Decoration::Patch).is_some() || self.member_deco(blk, 0, Decoration::Patch).is_some();
        let per_vertex = !patch && ((st == ShaderStage::Geometry && dir_in) || st == ShaderStage::TessControl || (st == ShaderStage::TessEvaluation && dir_in));
        // (Arrays of blocks that are not per-vertex stay with the interface variables of the members.)
        if per_vertex != array.is_some() {
            return Ok(false);
        }
        let mut member_types = Vec::with_capacity(members.len());
        for m in &members {
            let mut t = self.t(*m)?;
            if let SType::Array { elem, .. } = t {
                t = self.t(elem)?;
            }
            if !matches!(t, SType::Int { .. } | SType::Float { .. } | SType::Vector { .. }) {
                return Ok(false);
            }
            member_types.push(*m);
        }
        let mut next = self.deco0(g.id, Decoration::Location).map(i64::from);
        let mut made: Vec<(Global, indexmap::IndexMap<u32, Vec<u32>>)> = Vec::with_capacity(members.len());
        for (i, m) in member_types.iter().enumerate() {
            let Some(ml) = self.member_deco0(blk, i, Decoration::Location).map(i64::from).or(next) else { return Ok(false) };
            next = Some(ml + location_count_of(&self.gtype(*m)?));
            let mut decos: indexmap::IndexMap<u32, Vec<u32>> = indexmap::IndexMap::new();
            if let Some(vd) = self.decos.get(&g.id) {
                decos.extend(vd.iter().filter(|(k, _)| **k != Decoration::Location).map(|(k, v)| (*k, v.clone())));
            }
            if let Some(md) = self.member_decos.get(&blk).and_then(|d| d.get(&(i as u32))) {
                decos.extend(md.iter().map(|(k, v)| (*k, v.clone())));
            }
            decos.insert(Decoration::Location, vec![ml as u32]);
            made.push((Global { id: 0, ty: g.ty, pointee: *m, sc: g.sc, init: None }, decos));
        }
        let mut ids = Vec::with_capacity(made.len());
        for (mut v, decos) in made {
            v.id = self.synth_id();
            if let Some(len) = array {
                let tid = self.synth_id();
                self.types.insert(tid, SType::Array { elem: v.pointee, len });
                v.pointee = tid;
            }
            self.decos.insert(v.id, decos);
            ids.push(v.id);
            out.push(v);
        }
        self.split_blocks.insert(g.id, SplitBlock { members: ids, per_vertex: array.is_some() });
        Ok(true)
    }

    /// Transform feedback capture of an output that shares its location through the Component decoration: one item for each
    /// component, read from the slot of the location group it lives in (the group's own accessor is a whole vec4).
    pub(crate) fn xfb_packed(&mut self, g: &Global, p: &Ptr, buffer: i64, offset: i64, stream: i64) -> R<()> {
        let gt = self.gtype(g.pointee)?;
        let (elem, n, array) = match &gt {
            GType::Array(of, n) => ((**of).clone(), (*n).max(0), true),
            x => (x.clone(), 1, false),
        };
        let (kind, comps) = match &elem {
            GType::Scalar(k) => (*k, 1),
            GType::Vector(k, c) => (*k, *c as i64),
            _ => return Ok(()),
        };
        if kind == ScalarKind::Double {
            return Ok(());
        }
        self.xfb_varyings.push(XfbVarying { name: String::new(), size: if array { n } else { 1 }, gl_type: gl_type_enum(&elem) as i64, buffer, offset });
        for i in 0..n {
            let parts = self.csl_elem(&p.rep, if array { CslIdx::Const(i) } else { CslIdx::None });
            for (k, part) in parts.iter().enumerate().take(comps as usize) {
                self.xfb_items.push(XfbItem {
                    buffer,
                    offset: offset + (i * comps + k as i64) * 4,
                    acc: format!("{}[{}][{}]", p.ref_, part.s, part.c),
                    ty: GType::Scalar(kind),
                    stream: if stream != 0 { Some(stream) } else { None },
                });
            }
        }
        Ok(())
    }

    /// Component parts of element `i` (a constant, a u32 expression, or none for a non-array variable).
    pub(crate) fn csl_elem(&self, r: &RepRef, i: CslIdx) -> Vec<CslPart> {
        let Rep::CslArr { off, per, parts, .. } = &**r else { return Vec::new() };
        let base = match i {
            CslIdx::None => format!("{off}"),
            CslIdx::Const(i) => format!("{}", off + i * per),
            CslIdx::Dyn(s) => format!("({off}u + u32({s}) * {per}u)"),
        };
        parts.iter().map(|p| CslPart { s: if p.ds != 0.0 { format!("{base} + {}", crate::jsnum::fmt(p.ds)) } else { base.clone() }, c: crate::jsnum::fmt(p.c) }).collect()
    }

    /// Value stored in the component parts of a location group array `ref`.
    pub(crate) fn csl_load(&mut self, r: &str, parts: &[CslPart], ty: u32) -> R<String> {
        if parts.len() == 1 {
            return Ok(format!("{r}[{}][{}]", parts[0].s, parts[0].c));
        }
        let head = self.wt(ty)?;
        Ok(format!("{head}({})", parts.iter().map(|p| format!("{r}[{}][{}]", p.s, p.c)).collect::<Vec<_>>().join(", ")))
    }

    pub(crate) fn csl_store(&mut self, r: &str, parts: &[CslPart], v: &str) -> R<Vec<String>> {
        if parts.len() == 1 {
            return Ok(vec![format!("{r}[{}][{}] = {v};", parts[0].s, parts[0].c)]);
        }
        let tmp = self.tr.fresh("cs");
        let mut out = vec![format!("let {tmp} = {v};")];
        for (i, p) in parts.iter().enumerate() {
            out.push(format!("{r}[{}][{}] = {tmp}[{i}];", p.s, p.c));
        }
        Ok(out)
    }

    /// Keep the first n components of a vector-valued argument.
    pub(crate) fn trim_ev(&self, e: &EV, n: i64) -> EV {
        let have = if let GType::Vector(_, k) = &e.ty { *k as i64 } else { 1 };
        if have <= n {
            return e.clone();
        }
        let s = if let GType::Vector(s, _) = &e.ty { *s } else { ScalarKind::Float };
        EV::new(format!("({}).{}", e.code, swz_prefix(n.max(0) as usize)), vec(s, n as u32))
    }

    /// Index into a composite value: returns the sub-expression and its type.
    /// `code`, a value of the type `src`, as a value of the type `dst` of the same shape: members are copied one by one
    /// where the WGSL types differ (structures that are the same shape under different layouts are distinct types).
    pub(crate) fn logical_copy(&mut self, code: &str, src: u32, dst: u32) -> R<String> {
        self.enter()?;
        let r = self.logical_copy_inner(code, src, dst);
        self.leave();
        r
    }

    fn logical_copy_inner(&mut self, code: &str, src: u32, dst: u32) -> R<String> {
        if src == dst || self.wt(src)? == self.wt(dst)? {
            return Ok(code.to_string());
        }
        match (self.t(src)?, self.t(dst)?) {
            (SType::Struct { members: sm }, SType::Struct { members: dm }) if sm.len() == dm.len() => {
                let value = self.tr.fresh("cl");
                self.emit(&format!("let {value} = {code};"));
                let mut args = Vec::new();
                for (i, (s, d)) in sm.iter().zip(dm.iter()).enumerate() {
                    let (member, _) = self.subscript(&value, src, &i.to_string(), i as i64)?;
                    args.push(self.logical_copy(&member, *s, *d)?);
                }
                Ok(format!("{}({})", self.wt(dst)?, args.join(", ")))
            }
            (SType::Array { elem: se, len }, SType::Array { elem: de, .. }) => {
                let (value, out, i) = (self.tr.fresh("cl"), self.tr.fresh("cl"), self.tr.fresh("cl"));
                let wt = self.wt(dst)?;
                self.emit(&format!("let {value} = {code};"));
                self.emit(&format!("var {out}: {wt};"));
                self.emit(&format!("for (var {i} = 0u; {i} < {len}u; {i}++) {{"));
                let element = self.logical_copy(&format!("{value}[{i}]"), se, de)?;
                self.emit(&format!("  {out}[{i}] = {element};"));
                self.emit("}");
                Ok(out)
            }
            _ => Ok(code.to_string()),
        }
    }

    pub(crate) fn subscript(&mut self, code: &str, ty: u32, idx_code: &str, idx: i64) -> R<(String, u32)> {
        let t = self.t(ty)?;
        match t {
            SType::Vector { comp, .. } => {
                let c = if self.is64(comp) { format!("{code}[{idx}]") } else { format!("{code}.{}", swz(idx.max(0) as usize)) };
                Ok((c, comp))
            }
            SType::Matrix { col, .. } => Ok((format!("{code}[{idx_code}]"), col)),
            SType::Array { elem, .. } | SType::CoopMat { elem, .. } => Ok((format!("{code}[{idx_code}]"), elem)),
            SType::Struct { members } => {
                let f = self.field_names(ty)?.get(idx.max(0) as usize).cloned().unwrap_or_else(|| "undefined".into());
                Ok((format!("{code}.{f}"), members.get(idx.max(0) as usize).copied().unwrap_or(UNDEF)))
            }
            _ => fail("invalid composite index"),
        }
    }
}
