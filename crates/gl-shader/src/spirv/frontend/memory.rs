//! Memory representations: explicit layouts, load/store helpers, pointers. Ports `src/spirv/frontend/memory.ts`.
use std::rc::Rc;

use crate::error::CompileError;
use crate::layout::MemRep;
use crate::spirv::spirv::Decoration;
use crate::translator::stage_types::SpirvEnv;
use crate::translator::symbols::Handle;
use crate::types::{round_up, GType, ScalarKind};

use super::base::{HelperEntry, SpirvFrontend};
use super::ir::*;

/// Element argument of `cslElem`: `number | string | null`.
pub(crate) enum CslIdx {
    None,
    Const(i64),
    Dyn(String),
}

/// An access chain index: the constant value (when it is one) and its code.
pub(crate) struct Idx {
    pub c: Option<i64>,
    pub code: String,
    /// A module with 64-bit indexing: the index as a 64-bit integer, the WGSL `u32` expressions of its low and high words (a 32-bit index
    /// is extended by its signedness), for the access chains that step through raw blocks. Constant indices are in `c`.
    pub wide: Option<(String, String)>,
}

fn undefined_read(what: &str) -> CompileError {
    CompileError::internal(format!("Cannot read properties of undefined (reading '{what}')"))
}

/// The value of the atomic word `code`; a float (`s` is `f32`) is kept as the bits of an `atomic<u32>`.
fn atomic_read(code: &str, s: &str) -> String {
    if is_atomic64(s) {
        format!("vec2<u32>(atomicLoad(&{code}[0]), atomicLoad(&{code}[1]))")
    } else if s == "f32" {
        format!("bitcast<f32>(atomicLoad(&{code}))")
    } else {
        format!("atomicLoad(&{code})")
    }
}

/// Whether the atomic representation `s` is a 64-bit one (`u64`, `i64`, `f64`): two atomic words, read and written one after the
/// other (an atomic operation on it takes a lock, see `emit_atomic64`).
pub(crate) fn is_atomic64(s: &str) -> bool {
    s.ends_with("64")
}

/// The statement storing `v` to the atomic word `code` (see [`atomic_read`]).
fn atomic_write(code: &str, s: &str, v: &str) -> String {
    if is_atomic64(s) {
        format!("{{ let _a64v = {v}; atomicStore(&{code}[0], _a64v.x); atomicStore(&{code}[1], _a64v.y); }}")
    } else if s == "f32" {
        format!("atomicStore(&{code}, bitcast<u32>({v}));")
    } else {
        format!("atomicStore(&{code}, {v});")
    }
}

/// Whether a value of representation `rep` has atomic words in it (so it is copied one word at a time).
fn holds_atomics(rep: &Rep) -> bool {
    match rep {
        Rep::Atomic { .. } => true,
        Rep::Arr { elem, .. } => holds_atomics(elem),
        Rep::Struct { fields, .. } => fields.iter().any(|f| holds_atomics(f)),
        _ => false,
    }
}

/// JS `array.slice(a, b)` for non-negative bounds.
fn slice<T: Clone>(v: &[T], a: i64, b: i64) -> Vec<T> {
    let a = a.clamp(0, v.len() as i64) as usize;
    let b = b.clamp(0, v.len() as i64) as usize;
    if a >= b {
        Vec::new()
    } else {
        v[a..b].to_vec()
    }
}

impl SpirvFrontend {
    // ===========================================================================
    // Memory representations

    pub(crate) fn atomic_laid(&mut self, ty: u32) -> R<Laid> {
        let k = self.scalar_kind_of(ty);
        // 64 bits: two atomic words (WebGPU has no 64-bit atomics).
        if matches!(k, Some(ScalarKind::Int64 | ScalarKind::Uint64 | ScalarKind::Double)) && !matches!(self.t(ty)?, SType::Vector { .. }) {
            let s: &'static str = match k {
                Some(ScalarKind::Int64) => "i64",
                Some(ScalarKind::Double) => "f64",
                _ => "u64",
            };
            return Ok(Laid { rep: Rc::new(Rep::Atomic { s }), wgsl: "array<atomic<u32>, 2>".to_string(), size: 8, align: 8 });
        }
        if k != Some(ScalarKind::Int) && k != Some(ScalarKind::Uint) && k != Some(ScalarKind::Float) {
            return fail("atomic operations require a 32-bit integer or float");
        }
        // (A float is the bits of an `atomic<u32>`: the representation's `s` is `f32`, the word's type `u32`.)
        let s: &'static str = match k {
            Some(ScalarKind::Int) => "i32",
            Some(ScalarKind::Float) => "f32",
            _ => "u32",
        };
        let word = if s == "f32" { "u32" } else { s };
        let t = self.t(ty)?;
        if let SType::Vector { comp, n } = t {
            // Atomics on components of a vector (atomicAdd(b.v.x, 1)): the vector is stored as an array of atomic words.
            let wgsl = format!("array<atomic<{word}>, {n}>");
            return Ok(Laid {
                rep: Rc::new(Rep::Arr { elem: Rc::new(Rep::Atomic { s }), wrap: false, wgsl: wgsl.clone(), elem_type: comp, len: n }),
                wgsl,
                size: 4 * n,
                align: 4,
            });
        }
        Ok(Laid { rep: Rc::new(Rep::Atomic { s }), wgsl: format!("atomic<{word}>"), size: 4, align: 4 })
    }

    pub(crate) fn pad_struct(&mut self, inner: &str, size: i64) -> String {
        let name = format!("spvPad{}", self.counter);
        self.counter += 1;
        self.struct_defs.push(format!("struct {name} {{\n  @size({size}) v: {inner},\n}}"));
        name
    }

    /// Layout of a type inside an explicitly laid out (Offset/ArrayStride/MatrixStride) block.
    pub(crate) fn explicit_laid(&mut self, ty: u32, ms: Option<i64>, row_major: bool) -> R<Laid> {
        self.enter()?;
        let r = self.explicit_laid_inner(ty, ms, row_major);
        self.leave();
        r
    }

    fn explicit_laid_inner(&mut self, ty: u32, ms: Option<i64>, row_major: bool) -> R<Laid> {
        let key = format!("{ty}/{}/{row_major}", ms.map(|m| m.to_string()).unwrap_or_default());
        if let Some(c) = self.laid_cache.get(&key) {
            return Ok(c.clone());
        }
        let r = self.compute_explicit(ty, ms, row_major)?;
        self.laid_cache.insert(key, r.clone());
        Ok(r)
    }

    pub(crate) fn compute_explicit(&mut self, ty: u32, ms: Option<i64>, row_major: bool) -> R<Laid> {
        let t = self.t(ty)?;
        match t {
            SType::Int { width, .. } | SType::Float { width } => {
                if width == 64 {
                    return Ok(Laid { rep: rep_nat(), wgsl: "vec2<u32>".into(), size: 8, align: 8 });
                }
                Ok(Laid { rep: rep_nat(), wgsl: self.wt(ty)?, size: 4, align: 4 })
            }
            SType::Bool => fail("bool cannot be stored in a block"),
            SType::Vector { n, .. } => {
                if self.scalar_kind_of(ty) == Some(ScalarKind::Bool) {
                    return fail("bool cannot be stored in a block");
                }
                // Double vectors are arrays of vec2<u32> (WGSL alignment 8; the explicit offsets give the GLSL alignment).
                if self.is64(ty) {
                    return Ok(Laid { rep: rep_nat(), wgsl: self.wt(ty)?, size: 8 * n, align: 8 });
                }
                Ok(Laid { rep: rep_nat(), wgsl: self.wt(ty)?, size: 4 * n, align: if n == 2 { 8 } else { 16 } })
            }
            SType::Matrix { col, n } => {
                let rows = self.comp_count(col)?;
                let cols = n;
                let dbl = self.is_double(ty);
                let vn = if row_major { cols } else { rows };
                let count = if row_major { rows } else { cols };
                let valign = if dbl || vn == 2 { 8 } else { 16 };
                let nat_stride = if dbl { 8 * vn } else { valign };
                let stride = ms.unwrap_or(if dbl { if vn == 2 { 16 } else { 32 } } else { nat_stride });
                if dbl && row_major {
                    return fail("row-major double matrices are not supported");
                }
                if !row_major && stride == nat_stride {
                    return Ok(Laid { rep: rep_nat(), wgsl: self.wt(ty)?, size: cols * nat_stride, align: valign });
                }
                if stride < vn * (if dbl { 8 } else { 4 }) || stride % valign != 0 {
                    return fail(format!("unsupported matrix stride {stride}"));
                }
                let vec_t = if dbl { format!("array<vec2<u32>, {vn}>") } else { format!("vec{vn}<f32>") };
                let pad = if stride == nat_stride { None } else { Some(self.pad_struct(&vec_t, stride)) };
                let wgsl = match &pad {
                    Some(p) => format!("array<{p}, {count}>"),
                    None => format!("array<{vec_t}, {count}>"),
                };
                Ok(Laid {
                    rep: Rc::new(Rep::Mat { row_major, wgsl: wgsl.clone(), cols, rows, padded: pad.is_some() }),
                    wgsl,
                    size: count * stride,
                    align: valign,
                })
            }
            SType::Array { elem: te, .. } | SType::RuntimeArray { elem: te } => {
                let elem = if self.atomic_keys.contains(&format!("A{ty}")) { self.atomic_laid(te)? } else { self.explicit_laid(te, ms, row_major)? };
                let nat_stride = round_up(elem.size, elem.align);
                let stride = self.deco0(ty, Decoration::ArrayStride).map(|x| x as i64).unwrap_or(nat_stride);
                if stride < elem.size || (elem.align != 0 && stride % elem.align != 0) {
                    return fail(format!("unsupported array stride {stride}"));
                }
                let len = if let SType::Array { len, .. } = t { len } else { -1 };
                let dims = if len < 0 { String::new() } else { format!(", {len}") };
                if stride == nat_stride {
                    let wgsl = format!("array<{}{dims}>", elem.wgsl);
                    let rep = if matches!(*elem.rep, Rep::Nat) {
                        rep_nat()
                    } else {
                        Rc::new(Rep::Arr { elem: elem.rep.clone(), wrap: false, wgsl: wgsl.clone(), elem_type: te, len })
                    };
                    return Ok(Laid { rep, wgsl, size: if len < 0 { 0 } else { len * stride }, align: elem.align });
                }
                let pad = self.pad_struct(&elem.wgsl, stride);
                let wgsl = format!("array<{pad}{dims}>");
                Ok(Laid {
                    rep: Rc::new(Rep::Arr { elem: elem.rep.clone(), wrap: true, wgsl: wgsl.clone(), elem_type: te, len }),
                    wgsl,
                    size: if len < 0 { 0 } else { len * stride },
                    align: elem.align,
                })
            }
            SType::Struct { members } => {
                let fns = self.field_names(ty)?;
                let n = members.len();
                let mut fields: Vec<Laid> = Vec::new();
                let mut offsets: Vec<i64> = Vec::new();
                let mut nat_off = 0i64;
                let mut natural = true;
                let mut max_align = 1i64;
                for i in 0..n {
                    let off = self.member_deco0(ty, i, Decoration::Offset).map(|x| x as i64);
                    let mms = self.member_deco0(ty, i, Decoration::MatrixStride).map(|x| x as i64);
                    let rm = self.member_deco(ty, i, Decoration::RowMajor).is_some();
                    let f = if self.atomic_keys.contains(&format!("S{ty}.{i}")) {
                        self.atomic_laid(members[i])?
                    } else {
                        self.explicit_laid(members[i], mms, rm)?
                    };
                    let o = match off {
                        Some(o) => o,
                        None => round_up(if i > 0 { offsets[i - 1] + fields[i - 1].size } else { 0 }, f.align),
                    };
                    if i > 0 && o < offsets[i - 1] + fields[i - 1].size {
                        return fail("block members must be declared in increasing offset order without overlap");
                    }
                    if f.align != 0 && o % f.align != 0 {
                        return fail(format!("member offset {o} is not aligned for WGSL (required alignment {})", f.align));
                    }
                    let (fsize, falign, fnat) = (f.size, f.align, matches!(*f.rep, Rep::Nat));
                    fields.push(f);
                    offsets.push(o);
                    nat_off = round_up(nat_off, falign);
                    if nat_off != o || !fnat {
                        natural = false;
                    }
                    nat_off += fsize;
                    max_align = max_align.max(falign);
                }
                let last = if n > 0 { offsets[n - 1] + fields[n - 1].size } else { 0 };
                let size = round_up(last, max_align);
                if natural && n > 0 {
                    return Ok(Laid { rep: rep_nat(), wgsl: self.wt(ty)?, size, align: max_align });
                }
                let name = format!("{}x{}", self.struct_name(ty), self.counter);
                self.counter += 1;
                let mut lines: Vec<String> = Vec::new();
                if n > 0 && offsets[0] > 0 {
                    lines.push(format!("  @size({}) spvPad: u32,", offsets[0]));
                }
                for i in 0..n {
                    let size_attr = if i + 1 < n { format!("@size({})", offsets[i + 1] - offsets[i]) } else { String::new() };
                    let pre = if size_attr.is_empty() { String::new() } else { format!("{size_attr} ") };
                    lines.push(format!("  {pre}{}: {},", fns[i], fields[i].wgsl));
                }
                if n == 0 {
                    lines.push("  spvEmpty: u32,".into());
                }
                self.struct_defs.push(format!("struct {name} {{\n{}\n}}", lines.join("\n")));
                Ok(Laid {
                    rep: Rc::new(Rep::Struct { wgsl: name.clone(), fields: fields.iter().map(|f| f.rep.clone()).collect(), names: fns, ty }),
                    wgsl: name,
                    size,
                    align: max_align,
                })
            }
            o => fail(format!("type {} cannot be stored in a block", o.k())),
        }
    }

    /// Representation in natural address spaces (workgroup/private/function), only differs for atomics.
    pub(crate) fn natural_rep(&mut self, ty: u32) -> R<(RepRef, String)> {
        self.enter()?;
        let r = self.natural_rep_inner(ty);
        self.leave();
        r
    }

    fn natural_rep_inner(&mut self, ty: u32) -> R<(RepRef, String)> {
        if let Some(c) = self.nat_rep_cache.get(&ty) {
            return Ok(c.clone());
        }
        let t = self.t(ty)?;
        let mut r: (RepRef, String) = (rep_nat(), String::new());
        match &t {
            SType::Array { elem, .. } | SType::RuntimeArray { elem } => {
                let el: (RepRef, String) = if self.atomic_keys.contains(&format!("A{ty}")) {
                    let l = self.atomic_laid(*elem)?;
                    (l.rep, l.wgsl)
                } else {
                    self.natural_rep(*elem)?
                };
                if !matches!(*el.0, Rep::Nat) {
                    let len = if let SType::Array { len, .. } = &t { *len } else { -1 };
                    let wgsl = format!("array<{}{}>", el.1, if len < 0 { String::new() } else { format!(", {len}") });
                    r = (Rc::new(Rep::Arr { elem: el.0, wrap: false, wgsl: wgsl.clone(), elem_type: *elem, len }), wgsl);
                }
            }
            SType::Struct { members } => {
                let mut fs: Vec<(RepRef, String)> = Vec::new();
                for (i, m) in members.iter().enumerate() {
                    if self.atomic_keys.contains(&format!("S{ty}.{i}")) {
                        let l = self.atomic_laid(*m)?;
                        fs.push((l.rep, l.wgsl));
                    } else {
                        fs.push(self.natural_rep(*m)?);
                    }
                }
                if fs.iter().any(|f| !matches!(*f.0, Rep::Nat)) {
                    let fns = self.field_names(ty)?;
                    let name = format!("{}a", self.struct_name(ty));
                    let mut lines = Vec::new();
                    for (i, f) in fs.iter().enumerate() {
                        let w = if f.1.is_empty() { self.wt(members[i])? } else { f.1.clone() };
                        lines.push(format!("  {}: {},", fns[i], w));
                    }
                    self.struct_defs.push(format!("struct {name} {{\n{}\n}}", lines.join("\n")));
                    r = (Rc::new(Rep::Struct { wgsl: name.clone(), fields: fs.iter().map(|f| f.0.clone()).collect(), names: fns, ty }), name);
                }
            }
            _ => {}
        }
        if matches!(*r.0, Rep::Nat) {
            r = (r.0.clone(), self.wt(ty)?);
        }
        self.nat_rep_cache.insert(ty, r.clone());
        Ok(r)
    }

    /// Convert a stored representation (expression) of a value of `type` to its natural value.
    pub(crate) fn load_expr(&mut self, code: &str, rep: &RepRef, ty: u32) -> R<String> {
        match &**rep {
            Rep::Nat => Ok(code.to_string()),
            Rep::Cast { to, .. } => Ok(format!("bitcast<{to}>({code})")),
            Rep::Bool => Ok(format!("({code} != 0u)")),
            Rep::Mem(m) => self.tr.layout.load(code, m),
            Rep::Atomic { s } => Ok(atomic_read(code, s)),
            _ => Ok(format!("{}({code})", self.helper_fn(rep, ty, false)?)),
        }
    }

    /// Convert a natural value to the stored representation.
    pub(crate) fn store_expr(&mut self, code: &str, rep: &RepRef, ty: u32) -> R<String> {
        match &**rep {
            Rep::Nat => Ok(code.to_string()),
            Rep::Cast { from, .. } => Ok(format!("bitcast<{from}>({code})")),
            Rep::Bool => Ok(format!("select(0u, 1u, {code})")),
            Rep::Mem(_) => fail("cannot write to a uniform"),
            Rep::Atomic { .. } => fail("internal: atomic store"),
            _ => Ok(format!("{}({code})", self.helper_fn(rep, ty, true)?)),
        }
    }

    /// `dir`: false = 'ld', true = 'st'.
    pub(crate) fn helper_fn(&mut self, rep: &RepRef, ty: u32, store: bool) -> R<String> {
        let key = Rc::as_ptr(rep) as usize;
        let entry = self.helper_names.entry(key).or_insert_with(|| (rep.clone(), HelperEntry::default()));
        let existing = if store { entry.1.st.clone() } else { entry.1.ld.clone() };
        if let Some(e) = existing {
            return Ok(e);
        }
        let name = format!("spv{}{}", if store { "St" } else { "Ld" }, self.counter);
        self.counter += 1;
        {
            let entry = self.helper_names.get_mut(&key).unwrap();
            if store {
                entry.1.st = Some(name.clone());
            } else {
                entry.1.ld = Some(name.clone());
            }
        }
        let nat = self.wt(ty)?;
        let t = self.t(ty)?;
        let body: String;
        match &**rep {
            Rep::Arr { elem, wrap, wgsl, elem_type, len } => {
                if *len < 0 {
                    return fail("runtime-sized arrays cannot be loaded or stored as a whole");
                }
                let el = if *wrap { ".v" } else { "" };
                if matches!(**elem, Rep::Atomic { .. }) {
                    return fail("arrays of atomics cannot be loaded or stored as a whole");
                }
                body = if !store {
                    format!(
                        "fn {name}(v: {wgsl}) -> {nat} {{\n  var r: {nat};\n  for (var i = 0u; i < {len}u; i++) {{\n    r[i] = {};\n  }}\n  return r;\n}}",
                        self.load_expr(&format!("v[i]{el}"), elem, *elem_type)?
                    )
                } else {
                    format!(
                        "fn {name}(v: {nat}) -> {wgsl} {{\n  var r: {wgsl};\n  for (var i = 0u; i < {len}u; i++) {{\n    r[i]{el} = {};\n  }}\n  return r;\n}}",
                        self.store_expr("v[i]", elem, *elem_type)?
                    )
                };
            }
            Rep::Mat { row_major, wgsl, cols, rows, padded } => {
                let el = if *padded { ".v" } else { "" };
                let count = if *row_major { *rows } else { *cols };
                let vecs = (0..count).map(|i| format!("v[{i}]{el}")).collect::<Vec<_>>().join(", ");
                if !store {
                    body = if *row_major {
                        format!("fn {name}(v: {wgsl}) -> {nat} {{\n  return transpose(mat{rows}x{cols}<f32>({vecs}));\n}}")
                    } else {
                        format!("fn {name}(v: {wgsl}) -> {nat} {{\n  return {nat}({vecs});\n}}")
                    };
                } else {
                    let src = if *row_major { "transpose(v)" } else { "v" };
                    let assigns = (0..count).map(|i| format!("  r[{i}]{el} = m[{i}];")).collect::<Vec<_>>().join("\n");
                    body = format!("fn {name}(v: {nat}) -> {wgsl} {{\n  let m = {src};\n  var r: {wgsl};\n{assigns}\n  return r;\n}}");
                }
            }
            Rep::Struct { wgsl, fields, names, .. } => {
                let SType::Struct { members } = &t else { return Err(undefined_read("members")) };
                let fns = self.field_names(ty)?;
                if fields.iter().any(|f| matches!(**f, Rep::Atomic { .. })) {
                    return fail("structs containing atomics cannot be loaded or stored as a whole");
                }
                if !store {
                    let mut args = Vec::new();
                    for (i, m) in members.iter().enumerate() {
                        args.push(self.load_expr(&format!("v.{}", names[i]), &fields[i], *m)?);
                    }
                    body = format!("fn {name}(v: {wgsl}) -> {nat} {{\n  return {nat}({});\n}}", args.join(", "));
                } else {
                    let mut assigns = Vec::new();
                    for (i, m) in members.iter().enumerate() {
                        assigns.push(format!("  r.{} = {};", names[i], self.store_expr(&format!("v.{}", fns[i]), &fields[i], *m)?));
                    }
                    body = format!("fn {name}(v: {nat}) -> {wgsl} {{\n  var r: {wgsl};\n{}\n  return r;\n}}", assigns.join("\n"));
                }
            }
            Rep::Alen { len, elem, .. } => {
                let n = 8i64;
                let ones = |k: i64| if k < *len { format!("v[{k}]") } else { "1.0f".to_string() };
                body = if !store {
                    format!(
                        "fn {name}(v: array<{elem}, {n}>) -> {nat} {{\n  return {nat}({});\n}}",
                        (0..*len).map(|k| format!("v[{k}]")).collect::<Vec<_>>().join(", ")
                    )
                } else {
                    format!(
                        "fn {name}(v: {nat}) -> array<{elem}, {n}> {{\n  return array<{elem}, {n}>({});\n}}",
                        (0..n).map(ones).collect::<Vec<_>>().join(", ")
                    )
                };
            }
            Rep::Pv { fields, reps } => {
                let SType::Struct { members } = &t else { return Err(undefined_read("members")) };
                let fns = self.field_names(ty)?;
                if !store {
                    let mut args = Vec::new();
                    for (i, m) in members.iter().enumerate() {
                        args.push(self.load_expr(&format!("v.{}", fields[i]), &reps[i], *m)?);
                    }
                    body = format!("fn {name}(v: gl_PerVertex) -> {nat} {{\n  return {nat}({});\n}}", args.join(", "));
                } else {
                    let mut assigns = Vec::new();
                    for (i, m) in members.iter().enumerate() {
                        assigns.push(format!("  r.{} = {};", fields[i], self.store_expr(&format!("v.{}", fns[i]), &reps[i], *m)?));
                    }
                    body = format!("fn {name}(v: {nat}) -> gl_PerVertex {{\n  var r: gl_PerVertex;\n{}\n  return r;\n}}", assigns.join("\n"));
                }
            }
            _ => return fail("internal: no helper for representation"),
        }
        self.struct_defs.push(body);
        Ok(name)
    }

    // ===========================================================================
    // Pointers

    /// The lazily created member `i` of a builtin block pointer.
    pub(crate) fn member_ptr(&mut self, p: &Ptr, i: usize) -> R<Ptr> {
        match &p.member_fn {
            Some(mf) => {
                let mf = mf.clone();
                self.call_member_fn(&mf, i)
            }
            None => match p.members.as_ref().and_then(|m| m.get(i)) {
                Some(x) => Ok(x.clone()),
                None => Err(undefined_read("kind")),
            },
        }
    }

    pub(crate) fn load(&mut self, p: &Ptr) -> R<String> {
        match p.kind {
            PKind::Sel => {
                let tmp = self.tr.fresh("ld");
                let ty = self.wt(p.ty)?;
                self.emit(&format!("var {tmp}: {ty};"));
                self.emit_select(p, &mut |s, o| Ok(vec![format!("{tmp} = {};", s.load(o)?)]))?;
                return Ok(tmp);
            }
            PKind::Rowcol => {
                let Some(rc) = &p.rowcol else { return Err(undefined_read("rows")) };
                let parts: Vec<String> = (0..rc.rows).map(|k| format!("{}[{k}]{}[{}]", rc.base, rc.el, rc.col)).collect();
                return Ok(format!("vec{}<f32>({})", rc.rows, parts.join(", ")));
            }
            PKind::Members => {
                let t = self.t(p.ty)?;
                let SType::Struct { members } = t else { return fail("cannot load an array of interface blocks") };
                let head = self.wt(p.ty)?;
                let mut parts = Vec::new();
                for i in 0..members.len() {
                    let m = self.member_ptr(p, i)?;
                    parts.push(self.load(&m)?);
                }
                return Ok(format!("{head}({})", parts.join(", ")));
            }
            PKind::Handles => return fail("internal: load of handles"),
            PKind::AcArr => return fail("cannot load an array of atomic counters as a whole"),
            PKind::Raw => return self.raw_ptr_load(p),
            _ => {}
        }
        if matches!(*p.rep, Rep::Undef) {
            return Err(undefined_read("k"));
        }
        if let Rep::Atomic { s } = &*p.rep {
            return Ok(atomic_read(&p.ref_, s));
        }
        if let Rep::Arr { elem, len, .. } = &*p.rep {
            if let (Rep::Atomic { s }, SType::Vector { .. }) = (&**elem, self.t(p.ty)?) {
                let head = self.wt(p.ty)?;
                let parts: Vec<String> = (0..*len).map(|i| atomic_read(&format!("{}[{i}]", p.ref_), s)).collect();
                return Ok(format!("{head}({})", parts.join(", ")));
            }
        }
        if let Rep::Csl { parts } = &*p.rep {
            return self.csl_load(&p.ref_, parts, p.ty);
        }
        if let Rep::CslArr { len, .. } = &*p.rep {
            if *len == 0 {
                let parts = self.csl_elem(&p.rep, CslIdx::None);
                return self.csl_load(&p.ref_, &parts, p.ty);
            }
            let SType::Array { elem: et, .. } = self.t(p.ty)? else { return Err(undefined_read("elem")) };
            let head = self.wt(p.ty)?;
            let mut parts = Vec::new();
            for i in 0..*len {
                let ps = self.csl_elem(&p.rep, CslIdx::Const(i));
                parts.push(self.csl_load(&p.ref_, &ps, et)?);
            }
            return Ok(format!("{head}({})", parts.join(", ")));
        }
        if holds_atomics(&p.rep) {
            // (Atomic words are read one by one: a function cannot take them as a value.)
            let tmp = self.tr.fresh("ld");
            let ty = self.wt(p.ty)?;
            self.emit(&format!("var {tmp}: {ty};"));
            let mut out = Vec::new();
            self.atomic_copy(&p.rep, p.ty, &tmp, &p.ref_, false, &mut out)?;
            for l in &out {
                self.emit(l);
            }
            return Ok(tmp);
        }
        self.load_expr(&p.ref_, &p.rep, p.ty)
    }

    /// Copies the natural value `src` of `ty` to the stored location `dst` (`store`), or the stored `src` to the natural `dst`, one
    /// element at a time: the atomic words of an aggregate are read and written with `atomicLoad` and `atomicStore`.
    fn atomic_copy(&mut self, rep: &RepRef, ty: u32, dst: &str, src: &str, store: bool, out: &mut Vec<String>) -> R<()> {
        match &**rep {
            Rep::Atomic { s } => {
                out.push(if store { atomic_write(dst, s, src) } else { format!("{dst} = {};", atomic_read(src, s)) });
            }
            Rep::Arr { elem, wrap, len, elem_type, .. } if holds_atomics(elem) => {
                if *len < 0 {
                    return fail("runtime-sized arrays cannot be loaded or stored as a whole");
                }
                let i = self.tr.fresh("ai");
                let el = if *wrap { ".v" } else { "" };
                out.push(format!("for (var {i} = 0u; {i} < {len}u; {i}++) {{"));
                let (d, s) = if store { (format!("{dst}[{i}]{el}"), format!("{src}[{i}]")) } else { (format!("{dst}[{i}]"), format!("{src}[{i}]{el}")) };
                self.atomic_copy(elem, *elem_type, &d, &s, store, out)?;
                out.push("}".to_string());
            }
            Rep::Struct { fields, names, .. } => {
                let SType::Struct { members } = self.t(ty)? else { return Err(undefined_read("members")) };
                let fns = self.field_names(ty)?;
                for (i, m) in members.iter().enumerate() {
                    let (d, s) = if store { (format!("{dst}.{}", names[i]), format!("{src}.{}", fns[i])) } else { (format!("{dst}.{}", fns[i]), format!("{src}.{}", names[i])) };
                    self.atomic_copy(&fields[i], *m, &d, &s, store, out)?;
                }
            }
            _ if store => out.push(format!("{dst} = {};", self.store_expr(src, rep, ty)?)),
            _ => out.push(format!("{dst} = {};", self.load_expr(src, rep, ty)?)),
        }
        Ok(())
    }

    /// Declares the function `name(i)` that copies the variable `src` of `ty` to the element `i` of the buffer array `dst` when the
    /// value holds atomic words (a structure of them cannot be assigned as a whole): through a plain copy, word by word. `false`
    /// for a value that does not hold any.
    pub(crate) fn declare_atomic_hand_over(&mut self, rep: &RepRef, ty: u32, name: &str, src: &str, dst: &str) -> R<bool> {
        if !holds_atomics(rep) {
            return Ok(false);
        }
        let plain = self.wt(ty)?;
        let mut lines = Vec::new();
        self.atomic_copy(rep, ty, "vk_pl", src, false, &mut lines)?;
        self.atomic_copy(rep, ty, &format!("{dst}[vk_i]"), "vk_pl", true, &mut lines)?;
        self.global_decls.push(format!("fn {name}(vk_i: u32) {{\n  var vk_pl: {plain};\n  {}\n}}", lines.join("\n  ")));
        Ok(true)
    }

    pub(crate) fn store(&mut self, p: &Ptr, v: &str) -> R<Vec<String>> {
        if p.readonly {
            return fail("cannot write to a read-only variable");
        }
        if let Some(b) = &p.block {
            if b.borrow().kind == crate::translator::stage_types::BlockKind::Ubo {
                return fail("cannot write to a uniform block");
            }
            b.borrow_mut().written = true;
        }
        match p.kind {
            PKind::Sel => {
                let tmp = self.tr.fresh("s");
                let mut out = vec![format!("let {tmp} = {v};")];
                let saved = std::mem::take(&mut self.cur.out);
                let d = self.cur.depth;
                self.cur.depth = 0;
                self.emit_select(p, &mut |s, o| s.store(o, &tmp))?;
                out.extend(std::mem::replace(&mut self.cur.out, saved));
                self.cur.depth = d;
                return Ok(out);
            }
            PKind::Rowcol => {
                let Some(rc) = &p.rowcol else { return Err(undefined_read("rows")) };
                let tmp = self.tr.fresh("s");
                let mut out = vec![format!("let {tmp} = {v};")];
                for k in 0..rc.rows {
                    out.push(format!("{}[{k}]{}[{}] = {tmp}[{k}];", rc.base, rc.el, rc.col));
                }
                return Ok(out);
            }
            PKind::Members => {
                let tmp = self.tr.fresh("s");
                let t = self.t(p.ty)?;
                let mut out = vec![format!("let {tmp} = {v};")];
                let count = match &t {
                    SType::Struct { members } => members.len(),
                    _ => p.members.as_ref().map(|m| m.len()).ok_or_else(|| undefined_read("length"))?,
                };
                for i in 0..count {
                    let m = self.member_ptr(p, i)?;
                    let acc = if matches!(t, SType::Struct { .. }) {
                        format!("{tmp}.{}", self.field_names(p.ty)?[i])
                    } else {
                        format!("{tmp}[{i}]")
                    };
                    out.extend(self.store(&m, &acc)?);
                }
                return Ok(out);
            }
            PKind::Handles | PKind::AcArr => return fail("invalid store target"),
            PKind::Raw => return self.raw_ptr_store(p, v),
            _ => {}
        }
        if matches!(*p.rep, Rep::Undef) {
            return Err(undefined_read("k"));
        }
        if let Rep::Atomic { s } = &*p.rep {
            return Ok(vec![atomic_write(&p.ref_, s, v)]);
        }
        if let Rep::Arr { elem, len, .. } = &*p.rep {
            if let (Rep::Atomic { s }, SType::Vector { .. }) = (&**elem, self.t(p.ty)?) {
                let tmp = self.tr.fresh("s");
                let mut out = vec![format!("let {tmp} = {v};")];
                for i in 0..*len {
                    out.push(atomic_write(&format!("{}[{i}]", p.ref_), s, &format!("{tmp}[{i}]")));
                }
                return Ok(out);
            }
        }
        if let Rep::Csl { parts } = &*p.rep {
            return self.csl_store(&p.ref_, parts, v);
        }
        if let Rep::CslArr { len, .. } = &*p.rep {
            if *len == 0 {
                let parts = self.csl_elem(&p.rep, CslIdx::None);
                return self.csl_store(&p.ref_, &parts, v);
            }
            let tmp = self.tr.fresh("cs");
            let mut out = vec![format!("let {tmp} = {v};")];
            for i in 0..*len {
                let ps = self.csl_elem(&p.rep, CslIdx::Const(i));
                out.extend(self.csl_store(&p.ref_, &ps, &format!("{tmp}[{i}]"))?);
            }
            return Ok(out);
        }
        if holds_atomics(&p.rep) {
            let tmp = self.tr.fresh("s");
            let mut out = vec![format!("var {tmp} = {v};")];
            self.atomic_copy(&p.rep, p.ty, &p.ref_, &tmp, true, &mut out)?;
            return Ok(out);
        }
        // A constant array too long to be a WGSL value is stored in chunks (see `big_const`).
        if self.big_consts.contains_key(v) {
            if let (Rep::Nat, SType::Array { elem, .. }) = (&*p.rep, self.t(p.ty)?) {
                return Ok(self.store_big_const(&p.ref_, elem, v));
            }
        }
        // A component of a vector variable picked at run time: the vector is written whole, one component of it new. The
        // driver's compiler puts a store `v[i] = x` into the first component when an array is stored at the same index `i`
        // (the compiler of NVIDIA does, in a loop; reproduced with the shader of graphicsfuzz `create-color-in-do-while-for-loop`).
        if let Some(c) = &p.comp_of {
            let (var, idx, vty) = &**c;
            if let SType::Vector { n, .. } = self.t(*vty)? {
                let (vt, k) = (self.wt(*vty)?, self.tr.fresh("k"));
                let at = (0..n).map(|i| format!("{k} == {i}u")).collect::<Vec<_>>().join(", ");
                // (WebGPU clamps an index past the end to the last component.)
                return Ok(vec![
                    format!("let {k} = min(u32({idx}), {}u);", n - 1),
                    format!("{var} = select({var}, {vt}({}), vec{n}<bool>({at}));", self.store_expr(v, &p.rep, p.ty)?),
                ]);
            }
        }
        Ok(vec![format!("{} = {};", p.ref_, self.store_expr(v, &p.rep, p.ty)?)])
    }

    /// Statements storing the long constant array `name` (see `big_const`) to the array `dst`, a chunk at a time.
    fn store_big_const(&mut self, dst: &str, elem: u32, name: &str) -> Vec<String> {
        let per_chunk = self.chunk_items(elem);
        let id = self.big_consts[name];
        let len = match self.consts.get(&id).map(|c| &c.v) {
            Some(CVal::A(items)) => items.len(),
            _ => 0,
        };
        let mut out = Vec::new();
        for k in 0..len.div_ceil(per_chunk) {
            let n = per_chunk.min(len - k * per_chunk);
            let item = self.big_item(name, elem, k, "i");
            out.push(format!("for (var i = 0u; i < {n}u; i++) {{ {dst}[i + {}u] = {item}; }}", k * per_chunk));
        }
        out
    }

    /// The pointer to element `idx` of the aggregate `p` points to; for an array element it remembers the array and the index
    /// (`Ptr::elem_of`).
    pub(crate) fn step(&mut self, p: &Ptr, idx: &Idx) -> R<Ptr> {
        let clamped = self.clamped_index(p.ty, idx);
        let idx = clamped.as_ref().unwrap_or(idx);
        let mut q = self.step_inner(p, idx)?;
        if matches!(self.types.get(&p.ty), Some(SType::Array { .. } | SType::RuntimeArray { .. })) {
            q.elem_of = Some(Box::new((p.clone(), idx.code.clone())));
        }
        q.dyn_steps = p.dyn_steps.clone();
        if let (None, Some(&SType::Array { len, .. })) = (idx.c, self.types.get(&p.ty)) {
            q.dyn_steps.push((idx.code.clone(), len));
        }
        // (The vars of the function are found by their `Ptr::reference`.)
        if idx.c.is_none() && p.kind == PKind::Ref && p.block.is_none() && matches!(&*p.rep, Rep::Nat) && matches!(self.types.get(&p.ty), Some(SType::Vector { .. })) {
            let own = self.cur.fn_.vars.iter().any(|v| matches!(self.values.get(&v.w[1]), Some(Val::Ptr(vp)) if vp.ref_ == p.ref_));
            if own {
                q.comp_of = Some(Box::new((p.ref_.clone(), idx.code.clone(), p.ty)));
            }
        }
        Ok(q)
    }

    /// The index to use instead of `idx`, a constant past the end of the array, vector or matrix `ty`: the last element. SPIR-V
    /// leaves such an access undefined (a geometry shader reading one vertex more than its input array holds is one). WebGPU
    /// clamps a dynamic index into a fixed-size array that way, but a constant one out of range fails the whole module.
    fn clamped_index(&self, ty: u32, idx: &Idx) -> Option<Idx> {
        let len = match self.types.get(&ty)? {
            SType::Array { len, .. } => *len,
            SType::Vector { n, .. } | SType::Matrix { n, .. } => *n,
            _ => return None,
        };
        let c = idx.c.filter(|c| len > 0 && !(0..len).contains(c))?;
        let last = c.clamp(0, len - 1);
        Some(Idx { c: Some(last), code: last.to_string(), wide: None })
    }

    fn step_inner(&mut self, p: &Ptr, idx: &Idx) -> R<Ptr> {
        let t = self.t(p.ty)?;
        let elem_type = match &t {
            SType::Struct { members } => {
                let Some(c) = idx.c else { return fail("struct member index must be constant") };
                match usize::try_from(c).ok().and_then(|c| members.get(c)) {
                    Some(m) => *m,
                    None => UNDEF,
                }
            }
            SType::Array { elem, .. } | SType::RuntimeArray { elem } => *elem,
            SType::Vector { comp, .. } => *comp,
            SType::Matrix { col, .. } => *col,
            SType::CoopMat { elem, .. } => *elem,
            _ => return fail("invalid access chain"),
        };
        // An array of interface blocks stored per member: the index picks the element of each member's array.
        if let Some(ms) = &p.vertex_members {
            let mut elems = Vec::with_capacity(ms.len());
            for m in ms {
                elems.push(self.step(m, idx)?);
            }
            let mut q = Ptr::new(PKind::Members, "", rep_nat(), elem_type);
            q.members = Some(elems);
            q.readonly = p.readonly;
            return Ok(q);
        }
        let with_base = |mut q: Ptr| -> Ptr {
            q.readonly = p.readonly;
            q.block = p.block.clone();
            q.image = p.image.clone();
            q
        };
        match p.kind {
            PKind::Members => {
                let Some(c) = idx.c else {
                    // Dynamically uniform index into an array of blocks (one binding each).
                    if p.member_fn.is_some() || p.members.as_ref().map(|m| m.is_empty()).unwrap_or(true) {
                        return fail("dynamic indexing of interface blocks is not supported");
                    }
                    let mut q = Ptr::new(PKind::Sel, "", rep_nat(), elem_type);
                    q.sel = Some(Box::new(SelPtr { idx: idx.code.clone(), opts: p.members.clone().unwrap_or_default() }));
                    return Ok(q);
                };
                return self.member_ptr(p, c.max(0) as usize);
            }
            PKind::Sel => {
                let sel = p.sel.as_ref().ok_or_else(|| undefined_read("idx"))?;
                let mut opts = Vec::new();
                for o in &sel.opts {
                    opts.push(self.step(o, idx)?);
                }
                let mut q = p.clone();
                q.ty = elem_type;
                q.sel = Some(Box::new(SelPtr { idx: sel.idx.clone(), opts }));
                return Ok(q);
            }
            PKind::Handles => {
                // Elements are flattened: a constant index selects a slice; a dynamic one (or any index after one)
                // accumulates the flat element index into `dyn`.
                let per = self.opaque_count(elem_type)?;
                let mut q = p.clone();
                q.ty = elem_type;
                // (A bindless array has one handle: its element is always in the index.)
                let bindless = p.handles.as_ref().is_some_and(|h| h.first().is_some_and(|x| x.is_bindless()));
                // (An element of a very long array of storage buffers is a pointer into the arena.)
                if let Some(table) = p.handles.as_ref().and_then(|h| h.first()).filter(|x| x.is_bindless() && x.tex.ends_with("_B")).map(|x| x.tex.clone()) {
                    if !matches!(self.t(elem_type)?, SType::Array { .. } | SType::RuntimeArray { .. }) {
                        let at = format!("({} + i32({}) * {per}i)", p.dyn_.as_deref().unwrap_or("0i"), idx.code);
                        return Ok(self.bindless_block_element(&table, &at, elem_type));
                    }
                }
                if let (Some(c), None, false) = (idx.c, &p.dyn_, bindless) {
                    q.handles = Some(slice(p.handles.as_deref().unwrap_or(&[]), c * per, (c + 1) * per));
                    q.image = p.image.as_ref().map(|im| slice(im, c * per, (c + 1) * per));
                    return Ok(q);
                }
                q.dyn_ = Some(format!("({} + i32({}) * {per}i)", p.dyn_.as_deref().unwrap_or("0i"), idx.code));
                return Ok(q);
            }
            PKind::AcArr => {
                let et = self.t(elem_type)?;
                if matches!(et, SType::Array { .. }) {
                    // Arrays of arrays of counters: the element's first word.
                    let mut q = p.clone();
                    q.ty = elem_type;
                    q.ac_base = Some(format!(
                        "({} + u32({}) * {}u)",
                        p.ac_base.as_deref().unwrap_or("undefined"),
                        idx.code,
                        self.counter_count(elem_type)?
                    ));
                    return Ok(q);
                }
                return Ok(Ptr::reference(
                    format!("{}[{} + u32(_wacb_{}) + u32({})]", p.ref_, p.ac_base.as_deref().unwrap_or("undefined"), p.ref_, idx.code),
                    Rc::new(Rep::Atomic { s: "u32" }),
                    elem_type,
                ));
            }
            PKind::Rowcol => {
                let rc = p.rowcol.as_ref().ok_or_else(|| undefined_read("base"))?;
                return Ok(with_base(Ptr::reference(format!("{}[{}]{}[{}]", rc.base, idx.code, rc.el, rc.col), rep_nat(), elem_type)));
            }
            PKind::Raw => return self.raw_step(p, idx, elem_type),
            _ => {}
        }
        let rep = p.rep.clone();
        let rf = p.ref_.clone();
        if let Rep::CslArr { len, .. } = &*rep {
            if *len != 0 {
                let ci = match idx.c {
                    Some(c) => CslIdx::Const(c),
                    None => CslIdx::Dyn(idx.code.clone()),
                };
                let parts = self.csl_elem(&rep, ci);
                return Ok(with_base(Ptr::reference(rf, Rc::new(Rep::Csl { parts }), elem_type)));
            }
            let parts = self.csl_elem(&rep, CslIdx::None);
            let mut q = p.clone();
            q.rep = Rc::new(Rep::Csl { parts });
            return self.step(&q, idx);
        }
        if let Rep::Csl { parts } = &*rep {
            // A component of the slice: constant, or dynamic within one slot.
            if let Some(c) = idx.c {
                let part = usize::try_from(c).ok().and_then(|c| parts.get(c)).ok_or_else(|| undefined_read("s"))?;
                return Ok(with_base(Ptr::reference(format!("{rf}[{}][{}]", part.s, part.c), rep_nat(), elem_type)));
            }
            let first = parts.first().ok_or_else(|| undefined_read("s"))?;
            if parts.iter().any(|x| x.s != first.s) {
                return fail("dynamic indexing of a vector spanning two locations");
            }
            return Ok(with_base(Ptr::reference(format!("{rf}[{}][{}u + u32({})]", first.s, first.c, idx.code), rep_nat(), elem_type)));
        }
        if let Rep::Mem(m) = &*rep {
            if let SType::Struct { .. } = t {
                let f = self.field_names(p.ty)?.get(idx.c.unwrap_or(-1).max(0) as usize).cloned().unwrap_or_else(|| "undefined".into());
                let r = self.tr.layout.member(&rf, &f, m)?;
                let (code, mrep) = match r {
                    Some((c, mr)) => (c, mr),
                    None => (format!("{rf}.{f}"), MemRep::Nat(self.gtype(elem_type)?)),
                };
                let mut q = Ptr::reference(code, Rc::new(Rep::Mem(mrep)), elem_type);
                q.readonly = true;
                return Ok(q);
            }
            let r = self.tr.layout.index(&rf, &idx.code, m)?;
            let (code, mrep) = match r {
                Some((c, mr)) => (c, mr),
                None => (format!("{rf}[{}]", idx.code), MemRep::Nat(self.gtype(elem_type)?)),
            };
            let mut q = Ptr::reference(code, Rc::new(Rep::Mem(mrep)), elem_type);
            q.readonly = true;
            return Ok(q);
        }
        let ic = idx.c.unwrap_or(-1).max(0) as usize;
        match &t {
            SType::Struct { .. } => {
                if let Rep::Struct { names, fields, .. } = &*rep {
                    let n = names.get(ic).cloned().unwrap_or_else(|| "undefined".into());
                    let r = fields.get(ic).cloned().unwrap_or_else(|| Rc::new(Rep::Undef));
                    return Ok(with_base(Ptr::reference(format!("{rf}.{n}"), r, elem_type)));
                }
                if let Rep::Pv { fields, reps } = &*rep {
                    let n = fields.get(ic).cloned().unwrap_or_else(|| "undefined".into());
                    let r = reps.get(ic).cloned().unwrap_or_else(|| Rc::new(Rep::Undef));
                    return Ok(with_base(Ptr::reference(format!("{rf}.{n}"), r, elem_type)));
                }
                let n = self.field_names(p.ty)?.get(ic).cloned().unwrap_or_else(|| "undefined".into());
                Ok(with_base(Ptr::reference(format!("{rf}.{n}"), rep_nat(), elem_type)))
            }
            SType::Array { .. } | SType::RuntimeArray { .. } => {
                if let Rep::PvArr { field, elem } = &*rep {
                    return Ok(with_base(Ptr::reference(format!("{rf}[{}].{field}", idx.code), elem.clone(), elem_type)));
                }
                if let Rep::Arr { elem, wrap, .. } = &*rep {
                    return Ok(with_base(Ptr::reference(
                        format!("{rf}[{}]{}", idx.code, if *wrap { ".v" } else { "" }),
                        elem.clone(),
                        elem_type,
                    )));
                }
                Ok(with_base(Ptr::reference(format!("{rf}[{}]", idx.code), rep_nat(), elem_type)))
            }
            SType::Matrix { .. } => {
                if let Rep::Mat { row_major, padded, rows, .. } = &*rep {
                    if !*row_major {
                        return Ok(with_base(Ptr::reference(
                            format!("{rf}[{}]{}", idx.code, if *padded { ".v" } else { "" }),
                            rep_nat(),
                            elem_type,
                        )));
                    }
                    let mut q = Ptr::new(PKind::Rowcol, "", rep_nat(), elem_type);
                    q.rowcol = Some(RowCol { base: rf, col: idx.code.clone(), rows: *rows, el: if *padded { ".v".into() } else { String::new() } });
                    return Ok(with_base(q));
                }
                Ok(with_base(Ptr::reference(format!("{rf}[{}]", idx.code), rep_nat(), elem_type)))
            }
            SType::Vector { .. } => {
                if let Rep::Arr { elem, .. } = &*rep {
                    return Ok(with_base(Ptr::reference(format!("{rf}[{}]", idx.code), elem.clone(), elem_type)));
                }
                if let Rep::Cast { from, to } = &*rep {
                    let sc = |s: &str| -> String {
                        // s.replace(/^vec\d<(.*)>$/, '$1')
                        let b = s.as_bytes();
                        if s.len() >= 7 && s.starts_with("vec") && b[3].is_ascii_digit() && b[4] == b'<' && s.ends_with('>') {
                            s[5..s.len() - 1].to_string()
                        } else {
                            s.to_string()
                        }
                    };
                    return Ok(with_base(Ptr::reference(
                        format!("{rf}[{}]", idx.code),
                        Rc::new(Rep::Cast { from: sc(from), to: sc(to) }),
                        elem_type,
                    )));
                }
                Ok(with_base(Ptr::reference(format!("{rf}[{}]", idx.code), rep_nat(), elem_type)))
            }
            SType::CoopMat { .. } => Ok(with_base(Ptr::reference(format!("{rf}[{}]", idx.code), rep_nat(), elem_type))),
            _ => fail("invalid access chain"),
        }
    }

    /// Handles reachable through a dynamically indexed array of structs containing samplers: one flat index.
    pub(crate) fn select_handles(&mut self, p: &Ptr) -> R<(GType, Vec<Handle>, String)> {
        if p.kind == PKind::Handles {
            let hs = p.handles.clone().unwrap_or_default();
            if hs.len() != 1 && p.dyn_.is_none() {
                return fail("cannot load an array of samplers as a value");
            }
            return Ok((p.handle_type.clone().ok_or_else(|| undefined_read("handleType"))?, hs, p.dyn_.clone().unwrap_or_else(|| "0i".into())));
        }
        if p.kind != PKind::Sel {
            return fail("invalid sampler access");
        }
        let sel = p.sel.as_ref().ok_or_else(|| undefined_read("opts"))?;
        let mut inner = Vec::new();
        for o in &sel.opts {
            inner.push(self.select_handles(o)?);
        }
        let first = inner.first().ok_or_else(|| undefined_read("handles"))?;
        let n = first.1.len();
        let dyn_ = format!("(i32({}) * {n}i + {})", sel.idx, first.2);
        let gt = first.0.clone();
        let handles = inner.into_iter().flat_map(|x| x.1).collect();
        Ok((gt, handles, dyn_))
    }

    /// A switch over the elements of a dynamically indexed block array, running `body` for the selected one.
    pub(crate) fn emit_select(&mut self, p: &Ptr, body: &mut dyn FnMut(&mut SpirvFrontend, &Ptr) -> R<Vec<String>>) -> R<()> {
        let sel = p.sel.as_ref().ok_or_else(|| undefined_read("idx"))?;
        let n = sel.opts.len();
        let mut options: Vec<(Vec<String>, Vec<String>)> = Vec::with_capacity(n);
        for o in &sel.opts {
            let at = self.cur.out.len();
            let lines = body(self, o)?;
            options.push((self.cur.out.split_off(at), lines));
        }
        if let Some((e, lines)) = self.select_dynamic(&sel.idx, &options) {
            self.emit(&e);
            for l in lines {
                self.emit(&l);
            }
            return Ok(());
        }
        self.emit(&format!("switch (i32({})) {{", sel.idx));
        for (k, (emitted, lines)) in options.into_iter().enumerate() {
            self.emit(&format!("  {}: {{", if k == n - 1 { "default".to_string() } else { format!("case {k}i") }));
            self.cur.out.extend(emitted);
            for l in lines {
                self.emit(&format!("    {l}"));
            }
            self.emit("  }");
        }
        self.emit("}");
        Ok(())
    }

    /// The code of a switch over the elements of an array of raw blocks (Vulkan) as one: where the code of every element is the same
    /// but for the element's word accessors (`blk_<id>_<k>_ld`, `_st`), the accessors that take the element (`blk_<id>_dyn_ld(e, i)`,
    /// which the linker declares) are called with the element's index. A shader that indexes a hundred buffers at run time has a
    /// hundred switches of dozens of cases, and the adapters' compilers took many seconds over each such shader (the descriptor
    /// heap tests: half a minute where a hundred call sites make one call each).
    ///
    /// Returns the statement that makes the element's index (the index clamped to the last element, the `default` of the switch)
    /// and the statements that use it.
    fn select_dynamic(&mut self, idx: &str, options: &[(Vec<String>, Vec<String>)]) -> Option<(String, Vec<String>)> {
        if self.env != SpirvEnv::Vulkan || options.len() < 2 || options.iter().any(|(emitted, _)| !emitted.is_empty()) {
            return None;
        }
        let mut array = None;
        let mut common: Option<Vec<String>> = None;
        for (k, (_, lines)) in options.iter().enumerate() {
            let mut rewritten = Vec::with_capacity(lines.len());
            for l in lines {
                rewritten.push(dynamic_accessors(l, k, &mut array)?);
            }
            match &common {
                Some(c) if *c != rewritten => return None,
                Some(_) => {}
                None => common = Some(rewritten),
            }
        }
        array?;
        let e = self.tr.fresh("e");
        let last = options.len() - 1;
        let lines = common?.into_iter().map(|l| l.replace("@E@", &e)).collect();
        Some((format!("let {e} = select({last}u, u32(i32({idx})), u32(i32({idx})) < {last}u);"), lines))
    }
}

/// `line` with the word accessors of the element `k` of an array of raw blocks (`blk_<id>_<k>_ld(` and `_st(`) made the array's
/// (`blk_<id>_dyn_ld(@E@, `); `None` when the line names a block in another way. `array` is the `blk_<id>` of the lines so far.
fn dynamic_accessors(line: &str, k: usize, array: &mut Option<String>) -> Option<String> {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(at) = rest.find("blk_") {
        let (before, named) = rest.split_at(at);
        if before.chars().next_back().is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
            return None;
        }
        out.push_str(before);
        let digits = |s: &str| s.bytes().take_while(u8::is_ascii_digit).count();
        let after = &named[4..];
        let id = digits(after);
        let elem = after.get(id + 1..).map_or(0, digits);
        if id == 0 || elem == 0 || !after[id..].starts_with('_') {
            return None;
        }
        let tail = &after[id + 1 + elem..];
        let op = ["_ld(", "_st("].into_iter().find(|op| tail.starts_with(op))?;
        if after[id + 1..id + 1 + elem].parse::<usize>().ok()? != k {
            return None;
        }
        let name = format!("blk_{}", &after[..id]);
        if *array.get_or_insert_with(|| name.clone()) != name {
            return None;
        }
        out.push_str(&format!("{name}_dyn{}(@E@, ", &op[..op.len() - 1]));
        rest = &tail[op.len()..];
    }
    out.push_str(rest);
    Some(out)
}
