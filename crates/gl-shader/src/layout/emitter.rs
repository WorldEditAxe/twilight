//! Layout: LayoutEmitter, the WGSL declarations and conversion helpers for block member representations
//! (port of `src/glsl/layout/emitter.ts`).

use super::rep::*;
use crate::names::{wgsl_field_name, NameMapper};
use crate::types::*;
use crate::{CompileError, Result};
use indexmap::IndexMap;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(CompileError::internal(msg))
}

fn join_n(n: usize, f: impl Fn(usize) -> String) -> String {
    (0..n).map(f).collect::<Vec<_>>().join(", ")
}

/// A member passed to [`LayoutEmitter::block_struct`] (the object literal type of the TS parameter).
#[derive(Clone, Debug)]
pub struct BlockMemberIn {
    pub name: String,
    pub ty: GType,
    pub offset: Option<i64>,
    pub align: Option<i64>,
    pub atomic: bool,
    pub coherent: bool,
    pub exclude_opaque: bool,
    pub internal: bool,
}

impl BlockMemberIn {
    pub fn new(name: impl Into<String>, ty: GType) -> BlockMemberIn {
        BlockMemberIn { name: name.into(), ty, offset: None, align: None, atomic: false, coherent: false, exclude_opaque: false, internal: false }
    }
    fn ty(&self) -> &GType {
        &self.ty
    }
}

/// The result of [`LayoutEmitter::block_struct`] (`raw`: the block is stored as words).
#[derive(Clone, Debug, PartialEq)]
pub struct BlockStruct {
    pub members: Vec<BlockMemberLayout>,
    pub size: i64,
    pub text: String,
    pub raw: bool,
}

/// Clone: the name callbacks are shared (linker: `{ ...stage }` copies of a `TranslatedStage`).
#[derive(Clone)]
pub struct LayoutEmitter {
    defs: IndexMap<String, String>,
    rep_cache: HashMap<String, MemRep>,
    struct_name: Rc<dyn Fn(&str) -> String>,
    field_name: Rc<dyn Fn(&str) -> String>,
    /// Half floats are emulated in f32: blocks holding them are stored as words (raw representations).
    pub half_emu: bool,
    /// Memory barriers order the atomic word accesses of coherent members (no WGSL memory fence): loads are atomicAdd(0)
    /// and stores atomicExchange whose operands depend on _w_fz and whose results feed _w_acc (see memoryFenceDecls),
    /// so that the accesses after a barrier issue once those before it completed.
    pub fence: bool,
    loop_depth: i32,
}

impl LayoutEmitter {
    /// `struct_name` maps a GLSL struct name to its natural WGSL struct name; `field_name` maps a GLSL field name to
    /// the WGSL field name.
    pub fn new(struct_name: Box<dyn Fn(&str) -> String>, field_name: Box<dyn Fn(&str) -> String>) -> LayoutEmitter {
        LayoutEmitter {
            defs: IndexMap::new(),
            rep_cache: HashMap::new(),
            struct_name: Rc::from(struct_name),
            field_name: Rc::from(field_name),
            half_emu: false,
            fence: false,
            loop_depth: 0,
        }
    }

    /// Both callbacks are `names.ident` in the translator.
    pub fn with_names(names: Rc<RefCell<NameMapper>>) -> LayoutEmitter {
        let a = names.clone();
        let b = names;
        LayoutEmitter::new(Box::new(move |n| a.borrow_mut().ident(n)), Box::new(move |n| b.borrow_mut().ident(n)))
    }

    fn sname(&self, n: &str) -> String {
        (self.struct_name)(n)
    }
    fn fname(&self, n: &str) -> String {
        (self.field_name)(n)
    }

    fn def(&mut self, name: &str, text: String) {
        if !self.defs.contains_key(name) {
            self.defs.insert(name.to_string(), text);
        }
    }

    /// All variant structs and conversion helpers generated so far.
    pub fn definitions(&self) -> String {
        self.defs.values().cloned().collect::<Vec<_>>().join("\n")
    }

    pub fn nat_type(&self, t: &GType) -> Result<String> {
        wgsl_type(t, &|n| (self.struct_name)(n))
    }

    /// WGSL type spelling of a representation.
    pub fn type_of(&self, rep: &MemRep) -> Result<String> {
        Ok(match rep {
            MemRep::Nat(t) => self.nat_type(t)?,
            MemRep::Atomic(t) => format!("atomic<{}>", atomic_scalar(comp_kind(t))),
            MemRep::Avec { s, stored, .. } => format!("array<atomic<{}>, {stored}>", atomic_scalar(Some(*s))),
            MemRep::Apad(t) => format!("array<atomic<{}>, 4>", atomic_scalar(comp_kind(t))),
            MemRep::Amat { t, stored } => format!("array<array<atomic<u32>, {stored}>, {}>", t.c),
            MemRep::Adbl { t, slots } => {
                if matches!(t, GType::Scalar(_)) && *slots == 1 {
                    "array<atomic<u32>, 2>".to_string()
                } else {
                    format!("array<array<atomic<u32>, 2>, {slots}>")
                }
            }
            MemRep::Bool(t) => match t {
                GType::Vector(_, n) => format!("vec{n}<u32>"),
                _ => "u32".to_string(),
            },
            MemRep::Wrap4(t) => {
                let s = comp_kind(t).unwrap_or(ScalarKind::Float);
                format!("vec4<{}>", wgsl_scalar(if s == ScalarKind::Bool { ScalarKind::Uint } else { s }))
            }
            MemRep::Mat(m) => format!("array<vec4<f32>, {}>", m.c),
            MemRep::Rowmat { t, wide } => {
                let w = if *wide { 4 } else { t.c };
                if t.d {
                    format!("array<array<vec2<u32>, {w}>, {}>", t.r)
                } else {
                    format!("array<vec{w}<f32>, {}>", t.r)
                }
            }
            MemRep::Dwrap { slots, .. } => format!("array<vec2<u32>, {slots}>"),
            MemRep::Dmat { t, slots } => format!("array<array<vec2<u32>, {slots}>, {}>", t.c),
            MemRep::Rmcol { .. } => return err("internal: matrix column has no storage type"),
            MemRep::Array { wgsl, .. } => wgsl.clone(),
            MemRep::Struct { wgsl, .. } => wgsl.clone(),
            MemRep::Raw(_) => return err("internal: a raw block value has no storage type"),
        })
    }

    /// Representation of a value of type t inside a block with the given layout.
    /// `atomicPaths` lists leaf scalars that must be atomic (only top-level use is supported, handled by the caller).
    pub fn rep(&mut self, t: &GType, layout: Layout, exclude_opaque: bool) -> Result<MemRep> {
        let key = format!("{}:{}:{}", layout.as_str(), exclude_opaque, rep_key(t));
        if let Some(c) = self.rep_cache.get(&key) {
            return Ok(c.clone());
        }
        let r = self.compute_rep(t, layout, exclude_opaque)?;
        self.rep_cache.insert(key, r.clone());
        Ok(r)
    }

    fn compute_rep(&mut self, t: &GType, layout: Layout, exclude_opaque: bool) -> Result<MemRep> {
        // Bindless sampler / image values: their uvec2 handle storage.
        if handle_storage_changes(t) {
            let hs = handle_storage(t);
            return self.compute_rep(&hs, layout, exclude_opaque);
        }
        // Only opaque members (e.g. an array of structs of samplers): nothing is stored.
        if exclude_opaque && !matches!(t, GType::AtomicUint) && strip_opaque(t).is_none() {
            return Ok(MemRep::Nat(t.clone()));
        }
        let std140 = layout == BlockLayout::Std140;
        match t {
            GType::Scalar(s) | GType::Vector(s, _) => Ok(if *s == ScalarKind::Bool { MemRep::Bool(t.clone()) } else { MemRep::Nat(t.clone()) }),
            GType::Matrix(m) => {
                if m.d {
                    // dvec3 rows/columns have a 32-byte stride in both layouts.
                    if m.row_major {
                        return Ok(MemRep::Rowmat { t: *m, wide: m.c == 3 });
                    }
                    if m.r == 3 {
                        return Ok(MemRep::Dmat { t: *m, slots: 4 });
                    }
                    return Ok(MemRep::Nat(t.clone()));
                }
                if m.row_major {
                    return Ok(MemRep::Rowmat { t: *m, wide: std140 && m.c == 2 });
                }
                if std140 && m.r == 2 {
                    return Ok(MemRep::Mat(*m));
                }
                Ok(MemRep::Nat(t.clone()))
            }
            GType::AtomicUint => Ok(MemRep::Atomic(GType::Scalar(ScalarKind::Uint))),
            GType::Array(elem, n) => {
                let mut el = self.rep(elem, layout, exclude_opaque)?;
                let stripped = if exclude_opaque { strip_opaque(t) } else { None };
                let std_stride = layout_of(stripped.as_ref().unwrap_or(t), layout)?.stride.unwrap_or(0);
                let dbl = matches!(&**elem, GType::Scalar(s) | GType::Vector(s, _) if is64_kind(Some(*s)));
                if dbl && matches!(el, MemRep::Nat(_)) {
                    // std140: double array elements are 16 bytes; dvec3 elements are 32 bytes in both layouts.
                    let en = if let GType::Vector(_, n) = &**elem { *n } else { 1 };
                    if en == 1 && std140 {
                        el = MemRep::Dwrap { t: (**elem).clone(), slots: 2 };
                    } else if en == 3 {
                        el = MemRep::Dwrap { t: (**elem).clone(), slots: 4 };
                    }
                } else if matches!(el, MemRep::Nat(_) | MemRep::Bool(_))
                    && std140
                    && (matches!(&**elem, GType::Scalar(_)) || matches!(&**elem, GType::Vector(_, 2)))
                {
                    el = MemRep::Wrap4((**elem).clone());
                }
                if matches!(el, MemRep::Nat(_)) {
                    let nat = wgsl_layout_of(elem)?;
                    let nat_stride = round_up(nat.size, nat.align);
                    if nat_stride == std_stride {
                        return Ok(MemRep::Nat(t.clone()));
                    }
                    return err(format!("unsupported array layout for {}", type_name(t)));
                }
                let el_type = self.type_of(&el)?;
                let wgsl = if *n < 0 { format!("array<{el_type}>") } else { format!("array<{el_type}, {n}>") };
                Ok(MemRep::Array { elem: elem.clone(), n: *n, of: Rc::new(el), wgsl })
            }
            GType::Struct(st) => {
                // Opaque members are dropped; mixed nested structs keep their data members.
                let fields: Vec<(String, GType)> = if exclude_opaque {
                    st.fields.iter().filter_map(|f| strip_opaque(&f.ty).map(|ty| (f.name.clone(), ty))).collect()
                } else {
                    st.fields.iter().map(|f| (f.name.clone(), f.ty.clone())).collect()
                };
                let mut reps = Vec::new();
                for (name, ty) in &fields {
                    reps.push(MemField { name: name.clone(), rep: self.rep(ty, layout, exclude_opaque)? });
                }
                // Check whether the natural WGSL struct already has the std layout.
                if !(exclude_opaque && is_opaque_deep(t)) && reps.iter().all(|f| is_natural(&f.rep)) {
                    let std = struct_offsets(st, layout)?;
                    let nat = natural_offsets(st)?;
                    if std.size == nat.size
                        && std.offsets.iter().enumerate().all(|(i, o)| nat.offsets.get(i) == Some(o))
                        && std.align == nat.align
                    {
                        return Ok(MemRep::Nat(t.clone()));
                    }
                }
                let wgsl = format!(
                    "{}_{}{}{}",
                    self.sname(&st.name),
                    layout.as_str(),
                    if exclude_opaque { "_u" } else { "" },
                    if has_row_major(t) { format!("_rm{}", major_mask(t)) } else { String::new() }
                );
                let reps = Rc::new(reps);
                self.emit_variant(st, &wgsl, &reps, layout, &fields)?;
                Ok(MemRep::Struct { t: st.clone(), wgsl, fields: reps })
            }
            _ => err(format!("type {} cannot be stored in a block", type_name(t))),
        }
    }

    fn emit_variant(&mut self, t: &Rc<StructType>, wgsl: &str, rep_fields: &[MemField], layout: Layout, fields: &[(String, GType)]) -> Result<()> {
        let sub = StructType {
            name: t.name.clone(),
            fields: fields.iter().map(|(n, ty)| StructField { name: n.clone(), ty: ty.clone(), precision: None }).collect(),
        };
        let StructOffsets { offsets, size, .. } = struct_offsets(&sub, layout)?;
        let mut lines: Vec<String> = Vec::new();
        for (i, (name, ty)) in fields.iter().enumerate() {
            let end = if i + 1 < fields.len() { offsets[i + 1] } else { size };
            // dvec3/dvec4 have a 32-byte base alignment; @size of the previous member already places them, and
            // capping @align at 16 keeps the WGSL struct size equal to the GL one.
            let al = layout_of(ty, layout)?.align.min(16);
            lines.push(format!("  @align({al}) @size({}) {}: {},", end - offsets[i], self.fname(name), self.type_of(&rep_fields[i].rep)?));
        }
        // A struct of only opaque members has no data (never stored, but WGSL structs cannot be empty).
        if lines.is_empty() {
            lines.push("  _w_empty: u32,".to_string());
        }
        self.def(wgsl, format!("struct {wgsl} {{\n{}\n}}", lines.join("\n")));
        Ok(())
    }

    /// Emit a block's top-level struct with explicit offsets. Returns member layouts.
    pub fn block_struct(&mut self, wgsl_name: &str, members: &[BlockMemberIn], layout: Layout, prefix_bytes: i64) -> Result<BlockStruct> {
        if self.half_emu && prefix_bytes == 0 && members.iter().any(|m| contains_half(m.ty())) {
            return self.raw_block_struct(wgsl_name, members, layout);
        }
        let std140 = layout == BlockLayout::Std140;
        let lt_of = |m: &BlockMemberIn| -> Option<GType> { if m.exclude_opaque { strip_opaque(m.ty()) } else { Some(m.ty().clone()) } };
        let mut out: Vec<BlockMemberLayout> = Vec::new();
        let mut offset = prefix_bytes;
        for m in members {
            let Some(lt) = lt_of(m) else {
                return err(format!("member '{}' has no non-opaque data", m.name));
            };
            let l = layout_of(&lt, layout)?;
            let mut align = l.align;
            if let Some(a) = m.align {
                if a != 0 {
                    align = align.max(a);
                }
            }
            if let Some(mo) = m.offset {
                if mo < offset {
                    return err(format!("layout(offset={mo}) of '{}' overlaps a previous member", m.name));
                }
                if mo % l.align != 0 {
                    return err(format!("layout(offset={mo}) of '{}' is not aligned", m.name));
                }
                offset = mo;
            }
            offset = round_up(offset, align);
            let mut rep: MemRep;
            if m.atomic {
                // (64-bit integers keep the block layout: std140 array strides included. A struct, or an array of
                // them, is atomized field by field: `atomicAdd(cmds[i].instanceCount, 1u)` on a member
                // `DrawCommand cmds[]`.)
                rep = if contains64(m.ty()) || contains_struct(m.ty()) {
                    let r = self.rep(m.ty(), layout, false)?;
                    self.atomize(&r, layout, false)?
                } else {
                    atomic_rep(m.ty(), false)?
                };
            } else {
                rep = self.rep(m.ty(), layout, m.exclude_opaque)?;
                // coherent / volatile members: atomic words (no atomic form: plain accesses).
                if m.coherent && !m.exclude_opaque {
                    if let Ok(r) = self.atomize(&rep, layout, false) {
                        rep = r;
                    }
                }
            }
            let wgsl_name = if m.internal { m.name.clone() } else { self.fname(&m.name) };
            out.push(BlockMemberLayout { name: m.name.clone(), ty: m.ty().clone(), rep, offset, wgsl_name });
            offset += l.size;
        }
        let mut size = round_up(offset.max(4), if std140 { 16 } else { 4 });
        if !std140 {
            let mut a = 4;
            for m in members {
                let lt = lt_of(m).ok_or_else(|| CompileError::internal("internal: missing non-opaque type"))?;
                a = a.max(layout_of(&lt, layout)?.align);
            }
            size = round_up(offset, a);
        }
        let mut lines: Vec<String> = Vec::new();
        if prefix_bytes > 0 {
            let first = out.first().map(|m| m.offset).unwrap_or(size);
            lines.push(format!("  @size({}) _w_hdr: _WHeader,", first.max(prefix_bytes)));
            if out.is_empty() {
                size = size.max(prefix_bytes);
            }
        } else if !out.is_empty() && out[0].offset > 0 {
            // layout(offset) on the first member: padding before it.
            lines.push(format!("  @size({}) _w_pad0: u32,", out[0].offset));
        }
        for (i, m) in out.iter().enumerate() {
            let runtime = matches!(&m.ty, GType::Array(_, n) if *n < 0);
            let end = if i + 1 < out.len() { out[i + 1].offset } else { size };
            let lt = lt_of(&members[i]).ok_or_else(|| CompileError::internal("internal: missing non-opaque type"))?;
            // Larger GL alignments (align qualifiers, std140 dvec3/dvec4) come from the previous member's @size: @align > 16 would
            // round the WGSL struct size up past the GL block size (binding sizes must cover it).
            let al = layout_of(&lt, layout)?.align.max(members[i].align.unwrap_or(0)).min(16);
            let size_attr = if runtime { String::new() } else { format!(" @size({})", end - m.offset) };
            lines.push(format!("  @align({al}){size_attr} {}: {},", m.wgsl_name, self.type_of(&m.rep)?));
        }
        if lines.is_empty() {
            lines.push("  _w_empty: vec4<u32>,".to_string());
        }
        // A runtime-sized array needs a binding of one element rounded up to the WGSL struct's alignment, more than GL
        // requires (e.g. { uvec4 a; bool b[]; } bound with 20 bytes): such blocks are stored as words instead.
        let mut wgsl_align = 4;
        for (i, _m) in out.iter().enumerate() {
            let lt = lt_of(&members[i]).ok_or_else(|| CompileError::internal("internal: missing non-opaque type"))?;
            wgsl_align = wgsl_align.max(layout_of(&lt, layout)?.align.max(members[i].align.unwrap_or(0)).min(16));
        }
        if prefix_bytes == 0 {
            if let Some(last) = out.last() {
                if let GType::Array(of, n) = &last.ty {
                    if *n < 0
                        && !members.iter().any(|m| m.atomic || m.coherent || m.exclude_opaque || m.internal)
                        && (last.offset + layout_of(&GType::Array(of.clone(), 1), layout)?.size) % wgsl_align != 0
                    {
                        return self.raw_block_struct(wgsl_name, members, layout);
                    }
                }
            }
        }
        Ok(BlockStruct { members: out, size, text: format!("struct {wgsl_name} {{\n{}\n}}", lines.join("\n")), raw: false })
    }

    /// A block stored as words (see the raw representation): the GL offsets of its members.
    fn raw_block_struct(&mut self, wgsl_name: &str, members: &[BlockMemberIn], layout: Layout) -> Result<BlockStruct> {
        let mut out: Vec<BlockMemberLayout> = Vec::new();
        let mut offset = 0;
        let mut runtime = false;
        for m in members {
            let l = layout_of(m.ty(), layout)?;
            if let Some(mo) = m.offset {
                if mo < offset {
                    return err(format!("layout(offset={mo}) of '{}' overlaps a previous member", m.name));
                }
                if mo % l.align != 0 {
                    return err(format!("layout(offset={mo}) of '{}' is not aligned", m.name));
                }
                offset = mo;
            }
            offset = round_up(offset, l.align.max(m.align.unwrap_or(0)));
            out.push(BlockMemberLayout {
                name: m.name.clone(),
                ty: m.ty().clone(),
                rep: MemRep::Raw(RawRep::new(m.ty().clone(), layout, offset)),
                offset,
                wgsl_name: "_w_raw".to_string(),
            });
            if matches!(m.ty(), GType::Array(_, n) if *n < 0) {
                runtime = true;
            }
            offset += l.size;
        }
        let mut size = round_up(offset.max(4), if layout == BlockLayout::Std140 { 16 } else { 4 });
        if layout == BlockLayout::Std430 {
            let mut a = 4;
            for m in members {
                a = a.max(layout_of(m.ty(), layout)?.align);
            }
            size = round_up(offset.max(4), a);
        }
        let text = format!(
            "struct {wgsl_name} {{\n  _w_raw: array<u32{}>,\n}}",
            if runtime { String::new() } else { format!(", {}", size / 4) }
        );
        Ok(BlockStruct { members: out, size, text, raw: true })
    }

    /// Convert a stored representation (code is a reference expression) to its natural value.
    pub fn load(&mut self, code: &str, rep: &MemRep) -> Result<String> {
        match rep {
            MemRep::Raw(r) => {
                let w = if r.wrap { format!("{code}._w_raw") } else { code.to_string() };
                self.raw_load_at(&w, r, &r.t, 0, r.cs)
            }
            MemRep::Nat(_) => Ok(code.to_string()),
            MemRep::Atomic(t) => Ok(self.word_load(code, comp_kind(t))),
            MemRep::Avec { s, n, .. } => {
                let parts: Vec<String> = (0..*n as usize).map(|i| self.word_load(&format!("{code}[{i}]"), Some(*s))).collect();
                Ok(format!("vec{n}<{}>({})", wgsl_scalar(*s), parts.join(", ")))
            }
            MemRep::Apad(t) => Ok(self.word_load(&format!("{code}[0]"), comp_kind(t))),
            MemRep::Amat { t, .. } => {
                let (c, r) = (t.c as usize, t.r as usize);
                let cols = join_n(c, |i| {
                    format!("vec{r}<f32>({})", join_n(r, |j| self.word_load(&format!("{code}[{i}][{j}]"), Some(ScalarKind::Float))))
                });
                Ok(format!("mat{c}x{r}<f32>({cols})"))
            }
            MemRep::Adbl { t, slots } => {
                let half = |b: &str| {
                    format!(
                        "vec2<u32>({}, {})",
                        self.word_load(&format!("{b}[0]"), Some(ScalarKind::Uint)),
                        self.word_load(&format!("{b}[1]"), Some(ScalarKind::Uint))
                    )
                };
                if matches!(t, GType::Scalar(_)) {
                    return Ok(half(&if *slots == 1 { code.to_string() } else { format!("{code}[0]") }));
                }
                let n = if let GType::Vector(_, n) = t { *n as usize } else { 1 };
                Ok(format!("array<vec2<u32>, {n}>({})", join_n(n, |i| half(&format!("{code}[{i}]")))))
            }
            MemRep::Bool(t) => Ok(match t {
                GType::Vector(_, n) => format!("vec{n}<bool>({code})"),
                _ => format!("bool({code})"),
            }),
            MemRep::Wrap4(t) => {
                let n = if let GType::Vector(_, n) = t { *n as usize } else { 1 };
                let v = format!("{code}.{}", &"xyzw"[..n]);
                Ok(match t {
                    GType::Scalar(ScalarKind::Bool) => format!("bool({v})"),
                    GType::Vector(ScalarKind::Bool, _) => format!("vec{n}<bool>({v})"),
                    _ => v,
                })
            }
            MemRep::Mat(m) => {
                let cols: Vec<String> = (0..m.c).map(|i| format!("{code}[{i}].xy")).collect();
                Ok(format!("mat{}x2<f32>({})", m.c, cols.join(", ")))
            }
            MemRep::Dwrap { t, slots } => {
                let n = if let GType::Vector(_, n) = t { *n as usize } else { 1 };
                if n == 1 {
                    return Ok(format!("{code}[0]"));
                }
                let f = format!("_w_ld_dpad{n}_{slots}");
                self.def(
                    &f,
                    format!(
                        "fn {f}(v: array<vec2<u32>, {slots}>) -> array<vec2<u32>, {n}> {{\n  return array<vec2<u32>, {n}>({});\n}}",
                        join_n(n, |i| format!("v[{i}]"))
                    ),
                );
                Ok(format!("{f}({code})"))
            }
            MemRep::Dmat { t, .. } => {
                let (c, r) = (t.c as usize, t.r as usize);
                let f = format!("_w_ld_dmat{c}x{r}");
                let cols = join_n(c, |i| format!("array<vec2<u32>, {r}>({})", join_n(r, |j| format!("v[{i}][{j}]"))));
                let nat = self.nat_type(&GType::Matrix(*t))?;
                let text = format!("fn {f}(v: {}) -> {nat} {{\n  return {nat}({cols});\n}}", self.type_of(rep)?);
                self.def(&f, text);
                Ok(format!("{f}({code})"))
            }
            MemRep::Rowmat { t, wide } => {
                let (c, r) = (t.c as usize, t.r as usize);
                if t.d {
                    let f = format!("_w_ld_drm{c}x{r}");
                    let cols = join_n(c, |i| format!("array<vec2<u32>, {r}>({})", join_n(r, |j| format!("v[{j}][{i}]"))));
                    let nat = self.nat_type(&GType::Matrix(*t))?;
                    let text = format!("fn {f}(v: {}) -> {nat} {{\n  return {nat}({cols});\n}}", self.type_of(rep)?);
                    self.def(&f, text);
                    return Ok(format!("{f}({code})"));
                }
                let f = format!("_w_ld_rm{c}x{r}{}", if *wide { "w" } else { "" });
                let cols = join_n(c, |i| format!("vec{r}<f32>({})", join_n(r, |j| format!("v[{j}][{i}]"))));
                let text = format!("fn {f}(v: {}) -> mat{c}x{r}<f32> {{\n  return mat{c}x{r}<f32>({cols});\n}}", self.type_of(rep)?);
                self.def(&f, text);
                Ok(format!("{f}({code})"))
            }
            MemRep::Rmcol { t, base, col } => {
                let n = if let GType::Vector(_, n) = t { *n as usize } else { 1 };
                let d = matches!(t, GType::Vector(ScalarKind::Double, _));
                Ok(format!(
                    "{}({})",
                    if d { format!("array<vec2<u32>, {n}>") } else { format!("vec{n}<f32>") },
                    join_n(n, |j| format!("{base}[{j}][{col}]"))
                ))
            }
            MemRep::Array { n, of, wgsl, .. } => {
                if *n < 0 {
                    return err("cannot load a runtime-sized array as a value");
                }
                let tt = rep.t();
                // Atomic elements (coherent members, atomics) cannot be passed by value: element by element.
                if is_atomic_rep(of) {
                    if *n > 64 {
                        return err("cannot load an array of more than 64 atomic elements as a value");
                    }
                    let mut parts = Vec::new();
                    for i in 0..*n {
                        parts.push(self.load(&format!("{code}[{i}]"), of)?);
                    }
                    return Ok(format!("{}({})", self.nat_type(&tt)?, parts.join(", ")));
                }
                let nat = self.nat_type(&tt)?;
                // Both types in the name: float[2] and vec2[2] share the padded std140 layout array<vec4<f32>, 2>.
                let f = format!("_w_ld_{}__{}", mangle(wgsl), mangle(&nat));
                let inner = self.load("v[i]", of)?;
                self.def(
                    &f,
                    format!("fn {f}(v: {wgsl}) -> {nat} {{\n  var r: {nat};\n  for (var i = 0u; i < {n}u; i++) {{\n    r[i] = {inner};\n  }}\n  return r;\n}}"),
                );
                Ok(format!("{f}({code})"))
            }
            MemRep::Struct { t, wgsl, fields } => {
                let f = format!("_w_ld_{wgsl}");
                let nat = self.nat_type(&GType::Struct(t.clone()))?;
                // Opaque fields excluded from the variant cannot be reconstructed.
                if fields.len() != t.fields.len() {
                    return err(format!("struct '{}' containing opaque types cannot be used as a value", t.name));
                }
                // Atomic fields (coherent members) cannot be passed by value: loaded in place.
                if is_atomic_rep(rep) {
                    let mut parts = Vec::new();
                    for fl in fields.iter() {
                        parts.push(self.load(&format!("{code}.{}", self.fname(&fl.name)), &fl.rep)?);
                    }
                    return Ok(format!("{nat}({})", parts.join(", ")));
                }
                let mut args = Vec::new();
                for fl in fields.iter() {
                    args.push(self.load(&format!("v.{}", self.fname(&fl.name)), &fl.rep)?);
                }
                self.def(&f, format!("fn {f}(v: {wgsl}) -> {nat} {{\n  return {nat}({});\n}}", args.join(", ")));
                Ok(format!("{f}({code})"))
            }
        }
    }

    /// Convert a natural value to the stored representation (for whole-value stores). Not valid for atomics.
    pub fn store_value(&mut self, code: &str, rep: &MemRep) -> Result<String> {
        match rep {
            MemRep::Raw(_) => err("internal: raw stores use rawStores"),
            MemRep::Nat(_) => Ok(code.to_string()),
            MemRep::Atomic(_) | MemRep::Avec { .. } | MemRep::Apad(_) | MemRep::Amat { .. } | MemRep::Adbl { .. } => {
                err("internal: atomic store must use atomicStore")
            }
            MemRep::Bool(t) => Ok(match t {
                GType::Vector(_, n) => format!("vec{n}<u32>({code})"),
                _ => format!("u32({code})"),
            }),
            MemRep::Wrap4(t) => {
                let s = match comp_kind(t) {
                    Some(k) => wgsl_scalar(if k == ScalarKind::Bool { ScalarKind::Uint } else { k }),
                    None => "f32",
                };
                let mut code = code.to_string();
                if comp_kind(t) == Some(ScalarKind::Bool) {
                    code = match t {
                        GType::Vector(_, n) => format!("vec{n}<u32>({code})"),
                        _ => format!("u32({code})"),
                    };
                }
                let z = match s {
                    "f32" => "0.0f",
                    "i32" => "0i",
                    "u32" => "0u",
                    _ => "false",
                };
                if matches!(t, GType::Vector(..)) {
                    Ok(format!("vec4<{s}>({code}, {z}, {z})"))
                } else {
                    Ok(format!("vec4<{s}>({code}, {z}, {z}, {z})"))
                }
            }
            MemRep::Dwrap { t, slots } => {
                let n = if let GType::Vector(_, n) = t { *n as usize } else { 1 };
                let f = format!("_w_st_dpad{n}_{slots}");
                let el = join_n(*slots as usize, |i| {
                    if i < n {
                        if n == 1 { "v".to_string() } else { format!("v[{i}]") }
                    } else {
                        "vec2<u32>(0u, 0u)".to_string()
                    }
                });
                self.def(
                    &f,
                    format!(
                        "fn {f}(v: {}) -> array<vec2<u32>, {slots}> {{\n  return array<vec2<u32>, {slots}>({el});\n}}",
                        if n == 1 { "vec2<u32>".to_string() } else { format!("array<vec2<u32>, {n}>") }
                    ),
                );
                Ok(format!("{f}({code})"))
            }
            MemRep::Dmat { t, slots } => {
                let (c, r) = (t.c as usize, t.r as usize);
                let f = format!("_w_st_dmat{c}x{r}");
                let cols = join_n(c, |i| {
                    format!(
                        "array<vec2<u32>, {slots}>({})",
                        join_n(*slots as usize, |j| if j < r { format!("m[{i}][{j}]") } else { "vec2<u32>(0u, 0u)".to_string() })
                    )
                });
                let to = self.type_of(rep)?;
                let text = format!("fn {f}(m: {}) -> {to} {{\n  return {to}({cols});\n}}", self.nat_type(&GType::Matrix(*t))?);
                self.def(&f, text);
                Ok(format!("{f}({code})"))
            }
            MemRep::Mat(m) => {
                let f = format!("_w_st_mat{}x2", m.c);
                let cols: Vec<String> = (0..m.c).map(|i| format!("vec4<f32>(m[{i}], 0.0f, 0.0f)")).collect();
                self.def(
                    &f,
                    format!("fn {f}(m: mat{c}x2<f32>) -> array<vec4<f32>, {c}> {{\n  return array<vec4<f32>, {c}>({});\n}}", cols.join(", "), c = m.c),
                );
                Ok(format!("{f}({code})"))
            }
            MemRep::Rowmat { t, wide } => {
                let (c, r) = (t.c as usize, t.r as usize);
                if t.d {
                    let f = format!("_w_st_drm{c}x{r}");
                    let w = if *wide { 4 } else { c };
                    let rows = join_n(r, |j| {
                        format!(
                            "array<vec2<u32>, {w}>({})",
                            join_n(w, |i| if i < c { format!("m[{i}][{j}]") } else { "vec2<u32>(0u, 0u)".to_string() })
                        )
                    });
                    let to = self.type_of(rep)?;
                    let text = format!("fn {f}(m: {}) -> {to} {{\n  return {to}({rows});\n}}", self.nat_type(&GType::Matrix(*t))?);
                    self.def(&f, text);
                    return Ok(format!("{f}({code})"));
                }
                let f = format!("_w_st_rm{c}x{r}{}", if *wide { "w" } else { "" });
                let mut rows = Vec::new();
                for j in 0..r {
                    let mut comps: Vec<String> = (0..c).map(|i| format!("m[{i}][{j}]")).collect();
                    if *wide {
                        comps.push("0.0f".to_string());
                        comps.push("0.0f".to_string());
                    }
                    rows.push(format!("vec{}<f32>({})", if *wide { 4 } else { c }, comps.join(", ")));
                }
                let to = self.type_of(rep)?;
                self.def(&f, format!("fn {f}(m: mat{c}x{r}<f32>) -> {to} {{\n  return {to}({});\n}}", rows.join(", ")));
                Ok(format!("{f}({code})"))
            }
            MemRep::Rmcol { .. } => err("internal: matrix column stores are emitted per component"),
            MemRep::Array { n, of, wgsl, .. } => {
                if *n < 0 {
                    return err("cannot store a runtime-sized array");
                }
                let nat = self.nat_type(&rep.t())?;
                let f = format!("_w_st_{}__{}", mangle(wgsl), mangle(&nat));
                let inner = self.store_value("v[i]", of)?;
                self.def(
                    &f,
                    format!("fn {f}(v: {nat}) -> {wgsl} {{\n  var r: {wgsl};\n  for (var i = 0u; i < {n}u; i++) {{\n    r[i] = {inner};\n  }}\n  return r;\n}}"),
                );
                Ok(format!("{f}({code})"))
            }
            MemRep::Struct { t, wgsl, fields } => {
                let f = format!("_w_st_{wgsl}");
                let nat = self.nat_type(&GType::Struct(t.clone()))?;
                // `v` is the natural struct, whose fields have their declaration names (wgslFieldName).
                let mut args = Vec::new();
                for fl in fields.iter() {
                    args.push(self.store_value(&format!("v.{}", wgsl_field_name(&fl.name)), &fl.rep)?);
                }
                self.def(&f, format!("fn {f}(v: {nat}) -> {wgsl} {{\n  return {wgsl}({});\n}}", args.join(", ")));
                Ok(format!("{f}({code})"))
            }
        }
    }

    /// Representation of an element when indexing a stored array/matrix. Returns code suffix handling too.
    pub fn index(&self, code: &str, idx: &str, rep: &MemRep) -> Result<Option<(String, MemRep)>> {
        Ok(match rep {
            MemRep::Raw(r) => {
                let t = &r.t;
                let words = if r.wrap { format!("{code}._w_raw") } else { code.to_string() };
                let at = |stride: i64, et: GType, cs: Option<i64>| -> (String, MemRep) {
                    let d = format!("u32({idx}) * {stride}u");
                    let mut nr = RawRep::new(et, r.layout, r.off);
                    nr.dyn_ = Some(match &r.dyn_ {
                        Some(x) => format!("{x} + {d}"),
                        None => d,
                    });
                    if let Some(c) = cs {
                        if c != 0 {
                            nr.cs = Some(c);
                        }
                    }
                    (words.clone(), MemRep::Raw(nr))
                };
                match t {
                    GType::Array(of, _) => Some(at(layout_of(t, r.layout)?.stride.unwrap_or(0), (**of).clone(), None)),
                    GType::Vector(s, _) => {
                        let stride = match r.cs {
                            Some(c) => c,
                            None => layout_of(&GType::Scalar(*s), r.layout)?.size,
                        };
                        Some(at(stride, GType::Scalar(*s), None))
                    }
                    GType::Matrix(m) => {
                        let s = scalar_of_matrix(m);
                        let col = GType::Vector(s, m.r);
                        let ms = layout_of(t, r.layout)?.matrix_stride.unwrap_or(0);
                        Some(if m.row_major {
                            at(layout_of(&GType::Scalar(s), r.layout)?.size, col, Some(ms))
                        } else {
                            at(ms, col, None)
                        })
                    }
                    _ => None,
                }
            }
            MemRep::Array { of, .. } => Some((format!("{code}[{idx}]"), (**of).clone())),
            MemRep::Avec { s, .. } => Some((format!("{code}[{idx}]"), MemRep::Atomic(GType::Scalar(*s)))),
            MemRep::Amat { t, stored } => {
                Some((format!("{code}[{idx}]"), MemRep::Avec { s: ScalarKind::Float, n: t.r, stored: *stored }))
            }
            MemRep::Adbl { t, .. } => match t {
                GType::Vector(s, _) => Some((format!("{code}[{idx}]"), MemRep::Adbl { t: GType::Scalar(*s), slots: 1 })),
                _ => None,
            },
            MemRep::Mat(_) => Some((format!("{code}[{idx}].xy"), MemRep::Nat(GType::Vector(ScalarKind::Float, 2)))),
            MemRep::Rowmat { t, .. } => Some((
                format!("{code}[0][{idx}]"),
                MemRep::Rmcol {
                    t: GType::Vector(if t.d { ScalarKind::Double } else { ScalarKind::Float }, t.r),
                    base: code.to_string(),
                    col: idx.to_string(),
                },
            )),
            MemRep::Rmcol { t, base, col } => Some((
                format!("{base}[{idx}][{col}]"),
                MemRep::Nat(GType::Scalar(if matches!(t, GType::Vector(ScalarKind::Double, _)) { ScalarKind::Double } else { ScalarKind::Float })),
            )),
            MemRep::Dwrap { t, .. } => match t {
                GType::Vector(s, _) => Some((format!("{code}[{idx}]"), MemRep::Nat(GType::Scalar(*s)))),
                _ => None,
            },
            MemRep::Dmat { t, slots } => Some((
                format!("{code}[{idx}]"),
                MemRep::Dwrap { t: GType::Vector(ScalarKind::Double, t.r), slots: *slots },
            )),
            _ => None,
        })
    }

    /// The atomic representation of a stored value (coherent / volatile members: every access an atomic of 32-bit
    /// words, so that stores are visible to the other invocations): the same layout with atomic words. Errors for
    /// representations without one (row-major matrices, double matrices).
    pub fn atomize(&mut self, rep: &MemRep, layout: Layout, in_array: bool) -> Result<MemRep> {
        let t = rep.t();
        match rep {
            MemRep::Atomic(_) | MemRep::Avec { .. } | MemRep::Apad(_) | MemRep::Amat { .. } | MemRep::Adbl { .. } => return Ok(rep.clone()),
            MemRep::Nat(_) | MemRep::Bool(_) => match &t {
                GType::Scalar(s) | GType::Vector(s, _) => {
                    if is64_kind(Some(*s)) {
                        let slots = if let GType::Vector(_, n) = &t { if in_array && *n == 3 { 4 } else { *n } } else { 1 };
                        return Ok(MemRep::Adbl { t: t.clone(), slots });
                    }
                    // (vec3 array elements have a 16-byte stride.)
                    return Ok(match &t {
                        GType::Vector(s, n) => MemRep::Avec { s: *s, n: *n, stored: if in_array && *n == 3 { 4 } else { *n } },
                        _ => MemRep::Atomic(t.clone()),
                    });
                }
                GType::Matrix(m) if !m.d && !m.row_major => return Ok(MemRep::Amat { t: *m, stored: if m.r == 3 { 4 } else { m.r } }),
                GType::Array(..) => {
                    let ar = self.array_rep(&t, layout)?;
                    return self.atomize(&ar, layout, false);
                }
                GType::Struct(st) => {
                    let mut fields = Vec::new();
                    for f in &st.fields {
                        fields.push(MemField { name: f.name.clone(), rep: self.rep(&f.ty, layout, false)? });
                    }
                    let wgsl = format!("{}_{}", self.sname(&st.name), layout.as_str());
                    return self.atomize_struct(st, &fields, &wgsl, layout);
                }
                _ => {}
            },
            MemRep::Wrap4(_) => {
                if !is64_kind(comp_kind(&t)) {
                    return Ok(match &t {
                        GType::Scalar(_) => MemRep::Apad(t.clone()),
                        GType::Vector(s, n) => MemRep::Avec { s: *s, n: *n, stored: 4 },
                        _ => MemRep::Apad(t.clone()),
                    });
                }
            }
            MemRep::Mat(m) => return Ok(MemRep::Amat { t: *m, stored: 4 }),
            MemRep::Dwrap { slots, .. } => return Ok(MemRep::Adbl { t: t.clone(), slots: *slots }),
            MemRep::Array { elem, n, of, .. } => {
                let of = self.atomize(of, layout, true)?;
                let el = self.type_of(&of)?;
                let wgsl = if *n < 0 { format!("array<{el}>") } else { format!("array<{el}, {n}>") };
                return Ok(MemRep::Array { elem: elem.clone(), n: *n, of: Rc::new(of), wgsl });
            }
            MemRep::Struct { t, wgsl, fields } => return self.atomize_struct(t, fields, wgsl, layout),
            _ => {}
        }
        err(format!("no atomic representation of {}", type_name(&t)))
    }

    /// Array representation even where the natural WGSL array has the std layout (atomize).
    fn array_rep(&mut self, t: &GType, layout: Layout) -> Result<MemRep> {
        let r = self.rep(t, layout, false)?;
        if !matches!(r, MemRep::Nat(_)) {
            return Ok(r);
        }
        let GType::Array(elem, n) = t else { return Ok(r) };
        let of = self.rep(elem, layout, false)?;
        Ok(MemRep::Array { elem: elem.clone(), n: *n, of: Rc::new(of), wgsl: self.nat_type(t)? })
    }

    fn atomize_struct(&mut self, t: &Rc<StructType>, fields: &[MemField], wgsl: &str, layout: Layout) -> Result<MemRep> {
        let mut reps = Vec::new();
        for f in fields {
            reps.push(MemField { name: f.name.clone(), rep: self.atomize(&f.rep, layout, false)? });
        }
        let wgsl = format!("{wgsl}_atomic");
        let mut ftypes = Vec::new();
        for f in fields {
            match t.fields.iter().find(|x| x.name == f.name) {
                Some(x) => ftypes.push((f.name.clone(), x.ty.clone())),
                None => return err("internal: atomized member not found"),
            }
        }
        self.emit_variant(t, &wgsl, &reps, layout, &ftypes)?;
        Ok(MemRep::Struct { t: t.clone(), wgsl, fields: Rc::new(reps) })
    }

    /// Statements storing the natural value `v` (an expression evaluated several times) into an atomic representation.
    pub fn atomic_stores(&mut self, code: &str, rep: &MemRep, v: &str) -> Result<Vec<String>> {
        match rep {
            MemRep::Atomic(t) => Ok(vec![self.word_store(code, comp_kind(t), v)]),
            MemRep::Apad(t) => Ok(vec![self.word_store(&format!("{code}[0]"), comp_kind(t), v)]),
            MemRep::Avec { s, n, .. } => {
                Ok((0..*n as usize).map(|i| self.word_store(&format!("{code}[{i}]"), Some(*s), &format!("{v}.{}", &"xyzw"[i..i + 1]))).collect())
            }
            MemRep::Amat { t, stored } => {
                let mut out = Vec::new();
                for i in 0..t.c {
                    out.extend(self.atomic_stores(
                        &format!("{code}[{i}]"),
                        &MemRep::Avec { s: ScalarKind::Float, n: t.r, stored: *stored },
                        &format!("{v}[{i}]"),
                    )?);
                }
                Ok(out)
            }
            MemRep::Adbl { t, slots } => {
                let half = |s: &Self, b: &str, x: &str| {
                    vec![s.word_store(&format!("{b}[0]"), Some(ScalarKind::Uint), &format!("{x}.x")), s.word_store(&format!("{b}[1]"), Some(ScalarKind::Uint), &format!("{x}.y"))]
                };
                if matches!(t, GType::Scalar(_)) {
                    return Ok(half(self, &if *slots == 1 { code.to_string() } else { format!("{code}[0]") }, v));
                }
                let n = if let GType::Vector(_, n) = t { *n as usize } else { 1 };
                Ok((0..n).flat_map(|i| half(self, &format!("{code}[{i}]"), &format!("{v}[{i}]"))).collect())
            }
            MemRep::Array { n, of, .. } => {
                if *n < 0 {
                    return err("cannot store a runtime-sized array");
                }
                let i = format!("_wai{}", self.loop_depth);
                self.loop_depth += 1;
                let body = self.atomic_stores(&format!("{code}[{i}]"), of, &format!("{v}[{i}]"))?;
                self.loop_depth -= 1;
                let mut out = vec![format!("for (var {i} = 0u; {i} < {n}u; {i} = {i} + 1u) {{")];
                out.extend(body.into_iter().map(|l| format!("  {l}")));
                out.push("}".to_string());
                Ok(out)
            }
            MemRep::Struct { fields, .. } => {
                let mut out = Vec::new();
                for f in fields.iter() {
                    out.extend(self.atomic_stores(&format!("{code}.{}", self.fname(&f.name)), &f.rep, &format!("{v}.{}", wgsl_field_name(&f.name)))?);
                }
                Ok(out)
            }
            _ => err("internal: not an atomic representation"),
        }
    }

    /// Load of an atomic word standing for a GLSL scalar of kind s.
    pub fn word_load(&self, r: &str, s: Option<ScalarKind>) -> String {
        if !self.fence {
            return atomic_load_of(r, s);
        }
        let raw = if s == Some(ScalarKind::Int) {
            format!("_w_fli(atomicAdd(&{r}, bitcast<i32>(_w_fz)))")
        } else {
            format!("_w_fl(atomicAdd(&{r}, _w_fz))")
        };
        match s {
            Some(ScalarKind::Float) => format!("bitcast<f32>({raw})"),
            Some(ScalarKind::Bool) => format!("({raw} != 0u)"),
            _ => raw,
        }
    }

    /// Statement storing the GLSL scalar x of kind s into an atomic word.
    pub fn word_store(&self, r: &str, s: Option<ScalarKind>, x: &str) -> String {
        if !self.fence {
            return format!("atomicStore(&{r}, {});", atomic_bits(x, s));
        }
        if s == Some(ScalarKind::Int) {
            format!("_w_fli(atomicExchange(&{r}, ({x}) ^ bitcast<i32>(_w_fz)));")
        } else {
            format!("_w_fl(atomicExchange(&{r}, {} ^ _w_fz));", atomic_bits(x, s))
        }
    }

    pub fn member(&self, code: &str, field: &str, rep: &MemRep) -> Result<Option<(String, MemRep)>> {
        if let MemRep::Raw(r) = rep {
            let GType::Struct(t) = &r.t else { return Ok(None) };
            let Some(i) = t.fields.iter().position(|f| f.name == field) else { return Ok(None) };
            // (A block's members: their offsets, explicit ones included.)
            let off = match &r.offsets {
                Some(o) => o.get(i).copied().unwrap_or(0),
                None => struct_offsets(t, r.layout)?.offsets[i],
            };
            let mut nr = RawRep::new(t.fields[i].ty.clone(), r.layout, r.off + off);
            nr.dyn_ = r.dyn_.clone();
            return Ok(Some((if r.wrap { format!("{code}._w_raw") } else { code.to_string() }, MemRep::Raw(nr))));
        }
        let MemRep::Struct { fields, .. } = rep else { return Ok(None) };
        let Some(f) = fields.iter().find(|x| x.name == field) else { return Ok(None) };
        Ok(Some((format!("{code}.{}", self.fname(field)), f.rep.clone())))
    }
}

/// TS `handleStorage(t) !== t`: a bindless handle leaf (reached through arrays) is replaced.
fn handle_storage_changes(t: &GType) -> bool {
    match t {
        GType::Array(of, _) => handle_storage_changes(of),
        _ => is_handle_type(t),
    }
}

/// Whether t is a struct or an array of structs (at any depth).
fn contains_struct(t: &GType) -> bool {
    match t {
        GType::Array(of, _) => contains_struct(of),
        GType::Struct(_) => true,
        _ => false,
    }
}
