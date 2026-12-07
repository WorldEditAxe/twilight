//! Translator: indexing, member access, length(). Ports `src/glsl/translator/access.ts`.
//!
//! The TS narrows `e` with `Extract<Expr, { kind: 'Index' }>` etc.; here `e: &Expr` whose `kind` must be that variant.
#![allow(dead_code)] // some methods are only called from stubs of other files until the port is merged
use std::sync::LazyLock;

use regex::Regex;

use crate::ast::{Expr, ExprKind};
use crate::consteval::{num, ConstScalar, ConstVal};
use crate::error::{CompileError, Result};
use crate::jsnum;
use crate::layout::MemRep;
use crate::names::wgsl_field_name;
use crate::types::{
    contains_opaque, indexed_type, is64_kind, layout_of, strip_opaque, type_name, vec, GType, ScalarKind, INT,
};

use super::ast_walk::{expr_has_effects, map_expr};
use super::base::Translator;
use super::calls::{cs0, cs_str};
use super::stage_types::ShaderStage;
use super::symbols::{BlockFlat, Handle, OpaqueDyn, PtrKey, Storage, Sym, VarSymRef, EV};
use super::util::{array_element_count, array_leaf, const_code, index_const, parenthesize, parse_swizzle};

static RE_INDEX_SUFFIX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[(\d+)[iu]?\]").unwrap());
static RE_DOT_IDENT: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.([A-Za-z_][A-Za-z0-9_]*)").unwrap());

/// JS `a.slice(from, to)` of a vector (negative indices count from the end, out of range clamps).
fn js_slice<T: Clone>(v: &[T], from: i64, to: i64) -> Vec<T> {
    let len = v.len() as i64;
    let fix = |i: i64| if i < 0 { (len + i).max(0) } else { i.min(len) };
    let (a, b) = (fix(from), fix(to));
    if a >= b {
        return Vec::new();
    }
    v[a as usize..b as usize].to_vec()
}

fn const_int_value(c: &ConstVal) -> f64 {
    num(Some(&cs0(c)))
}

fn int_const(n: i64) -> EV {
    EV { simple: true, const_val: Some(ConstVal { ty: INT, v: vec![ConstScalar::Num(n as f64)] }), ..EV::new(format!("{n}i"), INT) }
}

impl Translator {
    // -- access -------------------------------------------------------------------------
    /// GLSL 1.10 section 4.1.9: an array without a declared size must be indexed with constant expressions. `e`: `Index`.
    pub(crate) fn check_implicit_index(&mut self, e: &Expr) -> Result<()> {
        let ExprKind::Index { base, index } = &e.kind else {
            return Err(CompileError::internal("checkImplicitIndex: not an index expression"));
        };
        let ExprKind::Ident(name) = &base.kind else { return Ok(()) };
        let tc = self.legacy_redecl.get("gl_TexCoord").and_then(|r| r.t.clone());
        let implicit = self.implicit_arrays.contains(name)
            || (self.compat && name == "gl_TexCoord" && !matches!(&tc, Some(GType::Array(_, n)) if *n > 0));
        if implicit && self.expr(index, &mut Vec::new(), true)?.const_val.is_none() {
            return self.fail(e.line, format!("'{name}': an implicitly sized array must be indexed with a constant expression"));
        }
        Ok(())
    }

    /// An index expression `e` (`ExprKind::Index`).
    pub(crate) fn index(&mut self, e: &Expr, pre: &mut Vec<String>) -> Result<EV> {
        let ExprKind::Index { base: ebase, index: eindex } = &e.kind else {
            return Err(CompileError::internal("index: not an index expression"));
        };
        if matches!(ebase.kind, ExprKind::Ident(_)) {
            self.block_operands.insert(ebase.id);
        }
        self.check_implicit_index(e)?;
        if self.compat && self.stage == ShaderStage::Fragment && self.tex_coord_reads.is_some() {
            if let ExprKind::Ident(bn) = &ebase.kind {
                if bn == "gl_TexCoord" {
                    let sym = self.lookup("gl_TexCoord");
                    let is_builtin = match &sym {
                        None => true,
                        Some(Sym::Var(v)) => v.borrow().storage == Storage::Builtin,
                        _ => false,
                    };
                    if is_builtin {
                        let c = self.expr(eindex, &mut Vec::new(), true)?.const_val;
                        match c {
                            Some(c) => {
                                let n = const_int_value(&c) as i64;
                                if let Some(set) = self.tex_coord_reads.as_mut() {
                                    set.insert(n);
                                }
                            }
                            None => self.tex_coord_reads = None,
                        }
                    }
                }
            }
        }
        let saved_base = self.index_base;
        self.index_base = Some(ebase.id);
        let base = self.expr(ebase, pre, false);
        self.index_base = saved_base;
        let base = base?;
        let ev = self.expr(eindex, pre, false)?;
        let mut idx = self.value(&ev)?;
        let ud = match (&ebase.kind, &base.root) {
            (ExprKind::Ident(_), Some(root)) => self.uniform_decls.get(&PtrKey(root.clone())).cloned(),
            _ => None,
        };
        if let Some(ud) = ud {
            let mut u = ud.borrow_mut();
            if let Some(us) = u.use_.as_mut() {
                if us.max != -1 {
                    // Arrays used only with constant indices are active up to the highest one (GL 4.6 §7.3.1).
                    match &idx.const_val {
                        Some(c) => us.max = (us.max as f64).max(const_int_value(c)) as i64,
                        None => us.max = -1,
                    }
                }
            }
        }
        self.check_distance_index(e, &idx)?;
        if base.handles.is_some() && idx.const_val.is_none() {
            // Before GLSL 4.00 / ARB_gpu_shader5, sampler arrays are indexed with constant expressions only. Image
            // arrays (ARB_shader_image_load_store) take any integer expression (dynamically uniform, else undefined).
            if self.es_version == 0
                && self.version >= 130
                && self.version < 400
                && matches!(array_leaf(&base.ty), GType::Sampler(_))
                && !self.extension_enabled("GL_ARB_gpu_shader5")
            {
                return self.fail(e.line, "sampler arrays must be indexed with constant expressions before GLSL 4.00");
            }
            idx = self.hoist(&idx, pre, false)?;
        }
        if !matches!(idx.ty, GType::Scalar(ScalarKind::Int | ScalarKind::Uint)) {
            return self.fail(e.line, "index must be an integer");
        }
        self.index_value(&base, &idx, e.line, Some(pre))
    }

    pub(crate) fn index_value(&mut self, base: &EV, idx: &EV, line: i64, mut pre: Option<&mut Vec<String>>) -> Result<EV> {
        let t = base.ty.clone();
        let Some(el) = indexed_type(&t) else {
            return self.fail(line, format!("'{}' cannot be indexed", type_name(&t)));
        };
        let od_root = base.root.clone();
        let od = base.opaque_dyn.clone();
        let root_has_opaque_members = od_root.as_ref().is_some_and(|r| r.borrow().opaque_members.is_some());
        if !self.no_opaque_dyn
            && root_has_opaque_members
            && base.handles.is_none()
            && contains_opaque(&el)
            && !matches!(el, GType::Sampler(_) | GType::Image(_))
            && (od.is_some() || idx.const_val.is_none())
        {
            // Array of structures holding samplers / images, indexed dynamically: track every element's member path.
            if idx.const_val.is_none()
                && (if self.es_version != 0 {
                    self.es_version < 320
                } else {
                    self.version >= 130 && self.version < 400 && !self.extension_enabled("GL_ARB_gpu_shader5")
                })
            {
                return self.fail(line, "arrays of structs containing samplers must be indexed with constant expressions");
            }
            let n = if let GType::Array(_, n) = &t { *n } else { 1 };
            let i = match &idx.const_val {
                Some(c) => format!("{}i", cs_str(c.v.first())),
                None => format!("i32({})", idx.code),
            };
            let od_root = od_root.clone().unwrap();
            let paths: Vec<String> = match &od {
                Some(o) => o.paths.clone(),
                None => vec![self.opaque_path(base, &od_root)],
            };
            let opaque_dyn = OpaqueDyn {
                paths: paths.iter().flat_map(|p| (0..n.max(0)).map(move |j| format!("{p}[{j}]"))).collect(),
                index: match &od {
                    Some(o) => format!("({}) * {n}i + {i}", o.index),
                    None => i.clone(),
                },
            };
            let mut data = EV { simple: true, root: Some(od_root.clone()), ..EV::new("", el.clone()) };
            if !base.code.is_empty() && strip_opaque(&el).is_some() {
                self.no_opaque_dyn = true;
                let r = self.index_value(&EV { opaque_dyn: None, ..base.clone() }, idx, line, None);
                self.no_opaque_dyn = false;
                data = r?;
            }
            return Ok(EV { opaque_dyn: Some(opaque_dyn), opaque_path: None, ..data });
        }
        let cc_root = base.root.clone();
        if let Some(cc) = &cc_root {
            let (cc_storage, cc_name, cc_code) = {
                let c = cc.borrow();
                (c.storage, c.name.clone(), c.code.clone())
            };
            if cc_storage == Storage::Builtin && (cc_name == "gl_ClipDistance" || cc_name == "gl_CullDistance") && base.code == cc_code {
                // gl_ClipDistance / gl_CullDistance are implicitly sized by their constant indices (GLSL 4.60 §7.1).
                let mut use_ = self
                    .clip_cull_use
                    .get(&cc_name)
                    .copied()
                    .unwrap_or(super::base_types::ClipCullUse { max: -1, dyn_line: -1 });
                if let Some(c) = &idx.const_val {
                    let i = const_int_value(c);
                    let declared = self.clip_cull_declared.get(&cc_name).copied();
                    let limit = declared
                        .unwrap_or_else(|| self.builtin_limit(if cc_name == "gl_ClipDistance" { "gl_MaxClipDistances" } else { "gl_MaxCullDistances" }));
                    if i < 0.0 || i >= limit as f64 {
                        return self.fail(line, format!("'{cc_name}': index {} out of range (size {limit})", jsnum::fmt(i)));
                    }
                    use_.max = (use_.max as f64).max(i) as i64;
                } else if use_.dyn_line < 0 {
                    use_.dyn_line = line;
                }
                self.clip_cull_use.insert(cc_name, use_);
            }
        }
        if let Some(c) = &idx.const_val {
            let i = const_int_value(c);
            let n: i64 = match &t {
                GType::Array(_, n) => *n,
                GType::Vector(_, n) => *n as i64,
                GType::Matrix(m) => m.c as i64,
                _ => 0,
            };
            if (n >= 0 || matches!(t, GType::Array(..))) && (i < 0.0 || (n >= 0 && i >= n as f64)) {
                return self.fail(line, format!("index {} out of range", jsnum::fmt(i)));
            }
        }
        if let (Some(handles), Some(base_dyn)) = (&base.handles, &base.dyn_index) {
            // Arrays of arrays of opaque types indexed dynamically: one flat element index (resolved with a switch).
            let n = if let GType::Array(_, n) = &t { *n } else { 1 };
            let per = if let GType::Array(of, _) = &t { array_element_count(of) } else { 1 };
            if let Some(c) = &idx.const_val {
                // A constant index below a dynamic one: keep only that element of each candidate (the others stay unused,
                // and unbound).
                let c = const_int_value(c) as i64;
                let p = base.dyn_per.unwrap_or(handles.len() as i64);
                let mut hs: Vec<Handle> = Vec::new();
                let mut k = 0i64;
                while k * p < handles.len() as i64 {
                    hs.extend(js_slice(handles, k * p + c * per, k * p + (c + 1) * per));
                    k += 1;
                    if p == 0 {
                        break;
                    }
                }
                return Ok(EV {
                    handles: Some(hs),
                    root: base.root.clone(),
                    simple: true,
                    dyn_index: Some(base_dyn.clone()),
                    dyn_per: Some(per),
                    ..EV::new("", el)
                });
            }
            return Ok(EV {
                handles: Some(handles.clone()),
                root: base.root.clone(),
                simple: true,
                dyn_index: Some(format!("(i32({base_dyn}) * {n}i + i32({}))", idx.code)),
                dyn_per: Some(per),
                ..EV::new("", el)
            });
        }
        if let Some(handles) = &base.handles {
            let Some(c) = &idx.const_val else {
                // ESSL 3.00 / 3.10 section 4.1.7.1: opaque arrays may only be indexed with constant integral expressions;
                // ESSL 3.20 and EXT / OES_gpu_shader5 allow dynamically uniform indices of sampler arrays.
                let is_sampler = matches!(array_leaf(&t), GType::Sampler(_));
                let dyn_ok = is_sampler
                    && (self.es_version >= 320
                        || self.es_ext_enabled.contains("GL_EXT_gpu_shader5")
                        || self.es_ext_enabled.contains("GL_OES_gpu_shader5"));
                if self.es_version >= 300 && !dyn_ok {
                    return self.fail(line, "opaque arrays can only be indexed with constant integral expressions in this ESSL version");
                }
                // Dynamically (uniformly) indexed opaque array: resolved with a switch at the use site.
                let per = if let GType::Array(of, _) = &t { array_element_count(of) } else { 1 };
                return Ok(EV {
                    handles: Some(handles.clone()),
                    root: base.root.clone(),
                    simple: true,
                    dyn_index: Some(idx.code.clone()),
                    dyn_per: Some(per),
                    ..EV::new("", el)
                });
            };
            let i = const_int_value(c) as i64;
            let per = if let GType::Array(of, _) = &t { array_element_count(of) } else { 1 };
            return Ok(EV {
                handles: Some(js_slice(handles, i * per, (i + 1) * per)),
                root: base.root.clone(),
                simple: true,
                ..EV::new("", el)
            });
        }
        if let Some(base_path) = &base.opaque_path {
            if base.code.is_empty() {
                // Element of an array of structs holding only opaque members: track the member path.
                let Some(c) = &idx.const_val else {
                    return self.fail(line, "arrays of structs containing samplers must be indexed with constant expressions");
                };
                return Ok(EV {
                    root: base.root.clone(),
                    simple: true,
                    opaque_path: Some(format!("{base_path}[{}]", cs_str(c.v.first()))),
                    ..EV::new("", el)
                });
            }
        }
        let root = base.root.clone();
        let block_array = root.as_ref().and_then(|r| r.borrow().block_array.clone());
        if let (Some(root), Some(block_array)) = (&root, &block_array) {
            if base.code.is_empty() {
                // Arrays (of arrays) of blocks: a flat element index; the last dimension selects the block.
                let prev = base.block_flat.clone();
                let n = if let GType::Array(_, n) = &t { *n } else { 1 };
                let flat: BlockFlat = match (&idx.const_val, &prev) {
                    (Some(c), p) if p.as_ref().is_none_or(|p| p.c.is_some()) => {
                        let pc = p.as_ref().and_then(|p| p.c).unwrap_or(0);
                        BlockFlat { c: Some(pc * n + const_int_value(c) as i64), e: None }
                    }
                    _ => {
                        let pe = match &prev {
                            Some(p) => match p.c {
                                Some(c) => format!("{c}i"),
                                None => p.e.clone().unwrap_or_default(),
                            },
                            None => "0i".to_string(),
                        };
                        let last = match &idx.const_val {
                            Some(c) => format!("{}i", cs_str(c.v.first())),
                            None => format!("i32({})", idx.code),
                        };
                        BlockFlat { c: None, e: Some(format!("({pe}) * {n}i + {last}")) }
                    }
                };
                if matches!(el, GType::Array(..)) {
                    return Ok(EV {
                        rep: base.rep.clone(),
                        root: Some(root.clone()),
                        simple: true,
                        lvalue: base.lvalue,
                        block_flat: Some(flat),
                        ..EV::new("", el)
                    });
                }
                if let Some(fc) = flat.c {
                    let Some(res) = usize::try_from(fc).ok().and_then(|i| block_array.get(i)) else {
                        return Err(CompileError::internal("Cannot read properties of undefined (reading 'blockName')"));
                    };
                    // Arrays of blocks: each element is its own resource (GL REFERENCED_BY_*).
                    let (block_name, wgsl_var) = {
                        let r = res.borrow();
                        (r.block_name.clone(), r.wgsl_var.clone())
                    };
                    self.used_resources.insert(format!("block:{block_name}"));
                    let mut sym = root.borrow().clone();
                    sym.code = wgsl_var.clone();
                    sym.block = Some(res.clone());
                    sym.ty = el.clone();
                    return Ok(EV {
                        rep: base.rep.clone(),
                        root: Some(sym.into_ref()),
                        simple: true,
                        lvalue: base.lvalue,
                        ..EV::new(wgsl_var, el)
                    });
                }
                // Dynamically uniform index (GLSL 4.00 / ARB_gpu_shader5): copy the selected uniform block (read only).
                if self.es_version == 0 && self.version < 400 && !self.extension_enabled("GL_ARB_gpu_shader5") {
                    return self.fail(line, "block arrays must be indexed with constant expressions before GLSL 4.00");
                }
                let Some(first) = block_array.first() else {
                    return Err(CompileError::internal("Cannot read properties of undefined (reading 'kind')"));
                };
                let first_is_ubo = first.borrow().kind == super::stage_types::BlockKind::Ubo;
                let Some(pre) = pre.as_deref_mut().filter(|_| first_is_ubo) else {
                    return self.fail(line, "dynamic indexing of shader storage block arrays is not supported");
                };
                for b in block_array {
                    let bn = b.borrow().block_name.clone();
                    self.used_resources.insert(format!("block:{bn}"));
                }
                let tmp = self.fresh("_wblk");
                let st = first.borrow().struct_name.clone();
                pre.push(format!("var {tmp}: {st};"));
                pre.push(format!("switch ({}) {{", flat.e.clone().unwrap_or_default()));
                for (k, b) in block_array.iter().enumerate() {
                    let wv = b.borrow().wgsl_var.clone();
                    let label = if k == block_array.len() - 1 { "default".to_string() } else { format!("case {k}i") };
                    pre.push(format!("  {label}: {{ {tmp} = {wv}; }}"));
                }
                pre.push("}".to_string());
                let mut sym = root.borrow().clone();
                sym.code = tmp.clone();
                sym.ty = el.clone();
                sym.block_array = None;
                return Ok(EV { rep: base.rep.clone(), root: Some(sym.into_ref()), simple: true, ..EV::new(tmp, el) });
            }
        }
        let ac_offset = root.as_ref().and_then(|r| r.borrow().ac_offset);
        if let (Some(root), Some(ac_offset), Some(MemRep::Array { of: rep_of, .. })) = (&root, ac_offset, &base.rep) {
            // Atomic counter array: offset into the counter buffer (arrays of arrays: one flat counter index).
            let wi = self.wgsl_index(idx)?;
            let flat = match &base.ac_flat {
                Some(prev) => format!("({prev}) * {}i + {wi}", if let GType::Array(_, n) = &t { *n } else { 1 }),
                None => wi,
            };
            if matches!(el, GType::Array(..)) {
                return Ok(EV {
                    rep: base.rep.clone(),
                    root: Some(root.clone()),
                    simple: base.simple && idx.simple,
                    lvalue: base.lvalue,
                    ac_flat: Some(flat),
                    ..EV::new(base.code.clone(), el)
                });
            }
            let code = format!("{}[{ac_offset} + _wacb_{} + {flat}]", base.code, base.code);
            return Ok(EV {
                rep: Some((**rep_of).clone()),
                root: Some(root.clone()),
                simple: base.simple && idx.simple,
                lvalue: base.lvalue,
                ac_flat: Some(flat),
                ..EV::new(code, el)
            });
        }
        let effects = base.effects || idx.effects;
        if let Some(rep) = &base.rep {
            if !matches!(rep, MemRep::Nat(_)) {
                // (A raw representation repeats the index in each component's address.)
                let ic = if matches!(rep, MemRep::Raw(_)) && !idx.simple && idx.const_val.is_none() && pre.is_some() {
                    self.hoist(idx, pre.as_deref_mut().unwrap(), false)?.code
                } else {
                    idx.code.clone()
                };
                if let Some((rcode, rrep)) = self.layout.index(&base.code, &ic, rep)? {
                    return Ok(EV {
                        rep: Some(rrep),
                        root: base.root.clone(),
                        lvalue: base.lvalue,
                        effects,
                        simple: base.simple && idx.simple,
                        ..EV::new(rcode, el)
                    });
                }
            }
        }
        if matches!(&t, GType::Array(_, n) if *n < 0) && base.rep.is_none() {
            return self.fail(line, "runtime array indexing outside a buffer");
        }
        let mut code = format!("{}[{}]", base.code, idx.code);
        if !base.lvalue
            && !base.simple
            && !matches!(&base.rep, Some(MemRep::Nat(_)))
            && matches!(t, GType::Vector(..) | GType::Matrix(_) | GType::Array(..))
        {
            // Indexing a temporary value is fine in WGSL; nothing special.
            code = format!("{}[{}]", parenthesize(&base.code), idx.code);
        }
        let cv = match (&base.const_val, &idx.const_val) {
            (Some(bc), Some(ic)) => index_const(bc, const_int_value(ic) as i64, &el),
            _ => None,
        };
        let rep = base.rep.as_ref().map(|_| MemRep::Nat(el.clone()));
        Ok(EV {
            lvalue: base.lvalue,
            root: base.root.clone(),
            effects,
            simple: base.simple && idx.simple,
            const_val: cv,
            rep,
            ..EV::new(code, el)
        })
    }

    pub(crate) fn wgsl_index(&mut self, idx: &EV) -> Result<String> {
        Ok(if matches!(idx.ty, GType::Scalar(ScalarKind::Uint)) { format!("i32({})", idx.code) } else { idx.code.clone() })
    }

    /// A member selection `e` (`ExprKind::Member`).
    pub(crate) fn member(&mut self, e: &Expr, pre: &mut Vec<String>) -> Result<EV> {
        let ExprKind::Member { base: ebase, name } = &e.kind else {
            return Err(CompileError::internal("member: not a member expression"));
        };
        self.block_operands.insert(ebase.id);
        let base = self.expr(ebase, pre, false)?;
        self.member_value(&base, name, e.line, pre)
    }

    pub(crate) fn member_value(&mut self, base: &EV, name: &str, line: i64, pre: &mut Vec<String>) -> Result<EV> {
        let t = base.ty.clone();
        if let GType::Struct(st) = &t {
            let Some(f) = st.fields.iter().find(|x| x.name == name) else {
                return self.fail(line, format!("'{name}': no such field in structure '{}'", st.name));
            };
            let ft = f.ty.clone();
            // Opaque member of a default-uniform struct.
            let root = base.root.clone();
            let od = base.opaque_dyn.clone();
            let root_has_members = root.as_ref().is_some_and(|r| r.borrow().opaque_members.is_some());
            if let (Some(root), Some(od)) = (&root, &od) {
                if root_has_members && contains_opaque(&ft) {
                    // Member of a dynamically selected structure: the member of every candidate element.
                    let paths: Vec<String> = od.paths.iter().map(|p| format!("{p}.{name}")).collect();
                    let leaves: Vec<Option<VarSymRef>> = {
                        let r = root.borrow();
                        let om = r.opaque_members.as_ref().unwrap();
                        paths.iter().map(|p| om.get(p).cloned()).collect()
                    };
                    if leaves.iter().all(|l| l.is_some()) {
                        let handles: Vec<Handle> =
                            leaves.iter().flat_map(|l| l.as_ref().unwrap().borrow().handles.clone().unwrap_or_default()).collect();
                        let per = if paths.is_empty() { 0 } else { handles.len() as i64 / paths.len() as i64 };
                        return Ok(EV {
                            handles: Some(handles),
                            root: leaves.first().cloned().flatten(),
                            simple: true,
                            dyn_index: Some(od.index.clone()),
                            dyn_per: Some(per),
                            ..EV::new("", ft)
                        });
                    }
                    let mut data = EV { root: Some(root.clone()), simple: true, ..EV::new("", ft.clone()) };
                    if !base.code.is_empty()
                        && strip_opaque(&ft).is_some()
                        && base.rep.as_ref().is_some_and(|r| !matches!(r, MemRep::Nat(_)))
                    {
                        if let Some((rc, rr)) = self.layout.member(&base.code, name, base.rep.as_ref().unwrap())? {
                            data = EV {
                                rep: Some(rr),
                                root: Some(root.clone()),
                                simple: base.simple,
                                effects: base.effects,
                                ..EV::new(rc, ft.clone())
                            };
                        }
                    }
                    return Ok(EV { opaque_dyn: Some(OpaqueDyn { paths, index: od.index.clone() }), ..data });
                }
            }
            if let Some(root) = &root {
                if root_has_members {
                    let path = format!("{}.{name}", self.opaque_path(base, root));
                    if contains_opaque(&ft) {
                        let leaf = root.borrow().opaque_members.as_ref().unwrap().get(&path).cloned();
                        if let Some(leaf) = leaf {
                            let handles = leaf.borrow().handles.clone();
                            return Ok(EV { handles, root: Some(leaf), simple: true, ..EV::new("", ft) });
                        }
                        // Struct (or array of structs) mixing opaque and data members: keep the data reference;
                        // opaque members below it are found again from the code path.
                        if !base.code.is_empty()
                            && strip_opaque(&ft).is_some()
                            && base.rep.as_ref().is_some_and(|r| !matches!(r, MemRep::Nat(_)))
                        {
                            if let Some((rc, rr)) = self.layout.member(&base.code, name, base.rep.as_ref().unwrap())? {
                                return Ok(EV {
                                    rep: Some(rr),
                                    root: Some(root.clone()),
                                    simple: base.simple,
                                    effects: base.effects,
                                    ..EV::new(rc, ft)
                                });
                            }
                        }
                        return Ok(EV { root: Some(root.clone()), simple: true, opaque_path: Some(path), ..EV::new("", ft) });
                    }
                }
            }
            if let Some(rep) = &base.rep {
                if !matches!(rep, MemRep::Nat(_)) {
                    let Some((rc, rr)) = self.layout.member(&base.code, name, rep)? else {
                        return self.fail(line, format!("'{name}': no such member"));
                    };
                    return Ok(EV {
                        rep: Some(rr),
                        root: base.root.clone(),
                        lvalue: base.lvalue,
                        effects: base.effects,
                        simple: base.simple,
                        opaque_path: match &base.opaque_path {
                            Some(p) if !p.is_empty() => Some(format!("{p}.{name}")),
                            _ => None,
                        },
                        ..EV::new(rc, ft)
                    });
                }
            }
            let code = format!("{}.{}", parenthesize(&base.code), wgsl_field_name(name));
            let rep = base.rep.as_ref().map(|_| MemRep::Nat(ft.clone()));
            return Ok(EV {
                lvalue: base.lvalue,
                root: base.root.clone(),
                effects: base.effects,
                simple: base.simple,
                rep,
                ..EV::new(code, ft)
            });
        }
        if matches!(t, GType::Vector(..) | GType::Scalar(_)) {
            let (s, n) = match &t {
                GType::Vector(s, n) => (*s, *n as usize),
                GType::Scalar(s) => (*s, 1),
                _ => unreachable!(),
            };
            let Some(idx) = parse_swizzle(name, n) else {
                return self.fail(line, format!("invalid swizzle '{name}' on {}", type_name(&t)));
            };
            if matches!(&base.rep, Some(MemRep::Avec { .. })) && idx.len() == 1 && matches!(t, GType::Vector(..)) {
                // Component of a vector with atomic components: a reference to that atomic.
                return Ok(EV {
                    rep: Some(MemRep::Atomic(vec(s, 1))),
                    lvalue: base.lvalue,
                    root: base.root.clone(),
                    effects: base.effects,
                    simple: base.simple,
                    ..EV::new(format!("{}[{}]", base.code, idx[0]), vec(s, 1))
                });
            }
            let v = self.value(base)?;
            let rt = vec(s, idx.len() as u32);
            let cv = v.const_val.as_ref().map(|c| ConstVal {
                ty: rt.clone(),
                v: idx.iter().map(|i| c.v.get(*i).copied().unwrap_or(ConstScalar::Num(f64::NAN))).collect(),
            });
            if is64_kind(Some(s)) {
                if let (Some(cv), true) = (&cv, idx.len() > 1) {
                    let code = const_code(cv, &|x| self.wgsl_type(x))?;
                    return Ok(EV { simple: true, const_val: Some(cv.clone()), ..EV::new(code, rt) });
                }
                if matches!(t, GType::Scalar(_)) {
                    if idx.len() == 1 {
                        return Ok(EV { const_val: cv.or(v.const_val.clone()), ..v });
                    }
                    let h = self.hoist(&v, pre, false)?.code;
                    let code = format!("{}({})", self.wgsl_type(&rt)?, idx.iter().map(|_| h.clone()).collect::<Vec<_>>().join(", "));
                    return Ok(EV { effects: v.effects, const_val: cv, ..EV::new(code, rt) });
                }
                if idx.len() == 1 {
                    return Ok(EV {
                        effects: v.effects,
                        simple: v.simple,
                        const_val: cv,
                        lvalue: base.lvalue,
                        root: base.root.clone(),
                        ..EV::new(format!("{}[{}]", parenthesize(&v.code), idx[0]), rt)
                    });
                }
                let h = self.hoist(&v, pre, false)?.code;
                let code = format!(
                    "{}({})",
                    self.wgsl_type(&rt)?,
                    idx.iter().map(|i| format!("{h}[{i}]")).collect::<Vec<_>>().join(", ")
                );
                return Ok(EV { effects: v.effects, const_val: cv, ..EV::new(code, rt) });
            }
            if matches!(t, GType::Scalar(_)) {
                if idx.len() == 1 {
                    return Ok(EV { const_val: cv.or(v.const_val.clone()), ..v });
                }
                let code = format!("{}({})", self.wgsl_type(&rt)?, v.code);
                return Ok(EV { effects: v.effects, const_val: cv, ..EV::new(code, rt) });
            }
            let sw: String = idx.iter().map(|i| ['x', 'y', 'z', 'w'][*i]).collect();
            return Ok(EV {
                effects: v.effects,
                simple: v.simple,
                const_val: cv,
                lvalue: base.lvalue && idx.len() == 1,
                root: base.root.clone(),
                ..EV::new(format!("{}.{sw}", parenthesize(&v.code)), rt)
            });
        }
        self.fail(line, format!("'{name}': member access on non-structure type {}", type_name(&t)))
    }

    pub(crate) fn opaque_path(&self, base: &EV, root: &VarSymRef) -> String {
        // Reconstruct the member path of base relative to the root uniform from its code.
        if let Some(p) = &base.opaque_path {
            return p.clone();
        }
        let prefix = root.borrow().code.clone();
        if base.code == prefix {
            return String::new();
        }
        // code looks like `_u.lights[1].foo`: convert to path; indices must be constants.
        let rest = base.code.get(prefix.len()..).unwrap_or("");
        let a = RE_INDEX_SUFFIX.replace_all(rest, "[${1}]");
        RE_DOT_IDENT.replace_all(&a, |c: &regex::Captures| format!(".{}", self.reverse_ident(&c[1]))).into_owned()
    }

    pub(crate) fn reverse_ident(&self, n: &str) -> String {
        n.strip_suffix('_').unwrap_or(n).to_string()
    }

    /// `length()` of `e` (`ExprKind::Length`).
    pub(crate) fn length_of(&mut self, e: &Expr, pre: &mut Vec<String>) -> Result<EV> {
        let ExprKind::Length(operand) = &e.kind else {
            return Err(CompileError::internal("lengthOf: not a length expression"));
        };
        let operand: &Expr = operand;
        // Subroutine uniform arrays (of arrays): `u.length()`, `u[i].length()`.
        let mut sub: &Expr = operand;
        let mut depth = 0usize;
        while let ExprKind::Index { base, .. } = &sub.kind {
            sub = base;
            depth += 1;
        }
        if let ExprKind::Ident(sn) = &sub.kind {
            if let Some(Sym::Var(sym)) = self.lookup(sn) {
                let su = sym.borrow().subroutine.clone();
                if let Some(su) = su {
                    let dims = su.borrow().dims.clone();
                    if depth >= dims.len() {
                        return self.fail(e.line, "length() requires an array, vector or matrix");
                    }
                    return Ok(int_const(dims[depth]));
                }
            }
        }
        if matches!(operand.kind, ExprKind::Ident(_)) {
            self.block_operands.insert(operand.id);
        }
        if self.es_version == 0 && self.version < 120 {
            return self.fail(e.line, "length() requires GLSL 1.20");
        }
        let op_ident: Option<&str> = if let ExprKind::Ident(n) = &operand.kind { Some(n) } else { None };
        let is_distance = |n: &str| n == "gl_ClipDistance" || n == "gl_CullDistance";
        if let Some(n) = op_ident {
            if is_distance(n) && self.es_version == 0 && self.distance_sizes.get(n).copied().unwrap_or(-1) < 0 {
                return self.fail(e.line, format!("length() of {n} requires a sized redeclaration"));
            }
        }
        // gl_ClipDistance / gl_CullDistance are stored as 8 elements: length() is the redeclared size.
        if let Some(n) = op_ident {
            if is_distance(n) && self.distance_sizes.get(n).copied().unwrap_or(-1) >= 0 && !self.lookup_user(n) {
                let sz = self.distance_sizes[n];
                return Ok(int_const(sz));
            }
        }
        // gl_in[i].gl_ClipDistance.length(): the size of the redeclared input gl_PerVertex member (checkGlInAccess
        // rejects an unsized one); the elements are stored as 8 (piglit clip-distance-in-explicitly-sized).
        if let ExprKind::Member { base: mb, name: mn } = &operand.kind {
            if mn == "gl_ClipDistance" {
                if let ExprKind::Index { base: ib, .. } = &mb.kind {
                    if matches!(&ib.kind, ExprKind::Ident(n) if n == "gl_in")
                        && !self.lookup_user("gl_in")
                        && self.in_clip_distance_size.unwrap_or(-1) >= 0
                    {
                        let n = self.in_clip_distance_size.unwrap();
                        return Ok(int_const(n));
                    }
                }
            }
        }
        // ARB_tessellation_shader / GLSL 4.60 section 4.3.9: gl_out is sized by the output layout declaration,
        // which must come before gl_out.length() (prescan only knows the size for code generation).
        if self.stage == ShaderStage::TessControl && op_ident == Some("gl_out") && !self.tess_vertices_declared {
            return self.fail(e.line, "gl_out.length() before the layout(vertices = N) out declaration");
        }
        // GLSL 4.60 section 4.1.9: length() of an implicitly sized array is an error.
        // ARB_shader_storage_buffer_object (GLSL 4.30) allows it, sized at link time.
        let late_length =
            self.es_version == 0 && (self.version >= 430 || self.extension_enabled("GL_ARB_shader_storage_buffer_object"));
        if let Some(n) = op_ident {
            if self.implicit_arrays.contains(n) && !late_length {
                return self.fail(e.line, format!("length() of the implicitly sized array '{n}'"));
            }
        }
        if let ExprKind::Member { base: mb, name: mn } = &operand.kind {
            if !late_length {
                let mut b: &Expr = mb;
                while let ExprKind::Index { base, .. } = &b.kind {
                    b = base;
                }
                if let ExprKind::Ident(bn) = &b.kind {
                    if self.implicit_members.contains(&format!("{bn}.{mn}")) {
                        return self.fail(e.line, format!("length() of the implicitly sized array '{mn}'"));
                    }
                }
            }
        }
        // `blocks[i].member.length()` with a dynamic block index: every element has the same sized member, so the
        // length is the one of element 0 (the index is still evaluated for its side effects).
        if let Some(dyn_) = self.find_dyn_block_index(Some(operand)) {
            if let ExprKind::Index { index: dyn_index, .. } = &dyn_.kind {
                let lit0 = Expr::new(dyn_.line, ExprKind::IntLit { value: 0, unsigned: false, big: None });
                let dyn_id = dyn_.id;
                let first = map_expr(operand, &mut |x: &Expr| {
                    if x.id == dyn_id {
                        if let ExprKind::Index { base, .. } = &x.kind {
                            return Some(Expr::new(x.line, ExprKind::Index { base: base.clone(), index: Box::new(lit0.clone()) }));
                        }
                    }
                    None
                });
                let t0 = self.expr(&first, &mut Vec::new(), false)?.ty;
                if let GType::Array(_, n0) = &t0 {
                    if *n0 >= 0 {
                        if expr_has_effects(dyn_index) {
                            let ev = self.expr(dyn_index, pre, false)?;
                            let v = self.value(&ev)?;
                            pre.push(format!("_ = {};", v.code));
                        }
                        return Ok(int_const(*n0));
                    }
                }
            }
        }
        // length() does not read the array (allowed on writeonly buffer arrays).
        let saved = self.in_length;
        self.in_length = true;
        let v = self.expr(operand, pre, false);
        self.in_length = saved;
        let v = v?;
        // The operand is still evaluated for its side effects, e.g. `(f()).length()`.
        if v.effects && !v.code.is_empty() {
            let vv = self.value(&v)?;
            pre.push(format!("_ = {};", vv.code));
        }
        let t = v.ty.clone();
        if let GType::Array(_, tn) = &t {
            let tn = *tn;
            // An unsized geometry shader input has no size before the input layout is declared (GLSL 4.60 section 4.3.4).
            if self.stage == ShaderStage::Geometry && !self.gs_in_set {
                if let Some(r) = &v.root {
                    let rn = r.borrow().name.clone();
                    if self.gs_unsized_inputs.contains(&rn) {
                        return self.fail(
                            e.line,
                            format!("length() of the unsized input '{rn}' before the input primitive layout is declared"),
                        );
                    }
                }
            }
            if tn >= 0 {
                return Ok(int_const(tn));
            }
            if let Some(MemRep::Raw(rr)) = &v.rep {
                let (words, byte) = self.layout.raw_base(&v.code, rr);
                let stride = layout_of(&t, rr.layout)?.stride;
                let stride = stride.map(|s| s.to_string()).unwrap_or_else(|| "undefined".to_string());
                return Ok(EV::new(format!("i32((arrayLength(&{words}) * 4u - {byte}) / {stride}u)"), INT));
            }
            return Ok(EV::new(format!("i32(arrayLength(&{}))", v.code), INT));
        }
        if let GType::Vector(_, n) = &t {
            return Ok(int_const(*n as i64));
        }
        if let GType::Matrix(m) = &t {
            return Ok(int_const(m.c as i64));
        }
        self.fail(e.line, "length() requires an array, vector or matrix")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn js_slice_clamps_like_array_slice() {
        let v = [1, 2, 3, 4, 5];
        assert_eq!(js_slice(&v, 1, 3), vec![2, 3]);
        assert_eq!(js_slice(&v, 3, 10), vec![4, 5]);
        assert_eq!(js_slice(&v, -2, 5), vec![4, 5]);
        assert_eq!(js_slice(&v, 4, 2), Vec::<i32>::new());
        assert_eq!(js_slice(&v, 0, -1), vec![1, 2, 3, 4]);
    }
}

