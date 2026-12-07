//! Translator: uniform / buffer blocks and shader input / output blocks (`blockDecl`, `interfaceBlock`). Ports the
//! second half of `src/glsl/translator/interfaces.ts` (the first half is in `interfaces.rs`).
#![allow(dead_code)]

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::LazyLock;

use indexmap::IndexSet;
use regex::Regex;

use crate::ast::{BlockDecl, Expr, ExprKind, MemberDecl, Qualifiers, StorageQualifier};
use crate::error::{CompileError, Result};
use crate::jsnum::to_int32;
use crate::layout::{BlockMemberIn, MemField, MemRep, RawRep};
use crate::names::wgsl_field_name;
use crate::types::{contains_opaque, layout_of, with_matrix_major, BlockLayout, GType, StructField, StructType};

use super::base::Translator;
use super::extensions::BindingKind;
use super::globals::QualWhere;
use super::stage_types::{BlockKind, BlockResMember, BlockResource, InterfaceVar, ShaderStage, XfbDecl, MAX_PATCH_VERTICES};
use super::symbols::{leaf_scalar_of_spec, Dir, Storage, Sym, VarSym};
use super::util::{location_count, sanitize, MAX_RESOURCE_ELEMENTS};

static RE_OPAQUE_MEMBER: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(\w*sampler|\w*image|atomic_uint)").unwrap());

/// `a <= 0 || (a & (a - 1)) !== 0` with JS int32 semantics.
fn not_pow2(a: i64) -> bool {
    a <= 0 || (to_int32(a as f64) & to_int32((a - 1) as f64)) != 0
}

/// A member of a uniform / buffer block under construction (the TS object literal of blockDecl).
struct BlockMem {
    name: String,
    ty: GType,
    offset: Option<i64>,
    align: Option<i64>,
    atomic: bool,
    coherent: bool,
    prec: Option<String>,
}

impl Translator {
    pub(crate) fn block_decl(&mut self, d: &BlockDecl) -> Result<()> {
        let q = &d.quals;
        let storage = q.storage;
        if d.block_name == "gl_PerVertex" {
            return self.per_vertex_redeclaration(d);
        }
        if d.block_name == "gl_PerFragment" {
            return Ok(());
        }
        let is_ub = storage == Some(StorageQualifier::Uniform) || storage == Some(StorageQualifier::Buffer);
        let storage_s = storage.map_or("undefined", |s| s.as_str());
        if let (true, Some(s)) = (is_ub, storage) {
            self.check_block_availability(s, d.line)?;
        }
        self.check_decl_only_layouts(q, d.line, false)?;
        if is_ub && (q.invariant || d.members.iter().any(|m| m.quals.invariant)) {
            return self.fail(d.line, format!("'invariant' cannot qualify {storage_s} blocks or their members"));
        }
        let is_io = storage == Some(StorageQualifier::In) || storage == Some(StorageQualifier::Out);
        if self.es_version != 0 {
            // ESSL 3.00 section 4.3.7: a block has members; its instance name differs from its block name.
            if d.members.is_empty() {
                return self.fail(d.line, format!("block '{}' has no members", d.block_name));
            }
            if d.instance_name.as_deref() == Some(d.block_name.as_str()) {
                return self.fail(d.line, format!("the instance name of block '{}' is its block name", d.block_name));
            }
            // ESSL 3.10: input / output blocks need GL_EXT_shader_io_blocks (also enabled by the geometry and tessellation
            // shader extensions; core in ESSL 3.20).
            if is_io {
                self.require_es_extension(
                    &[
                        "GL_EXT_shader_io_blocks",
                        "GL_OES_shader_io_blocks",
                        "GL_EXT_geometry_shader",
                        "GL_OES_geometry_shader",
                        "GL_EXT_tessellation_shader",
                        "GL_OES_tessellation_shader",
                    ],
                    "input and output blocks",
                    d.line,
                )?;
            }
            // ESSL 3.10 section 4.3.9: block arrays are one-dimensional.
            if d.instance_dims.len() > 1 {
                return self.fail(d.line, format!("block '{}' cannot be declared as an array of arrays", d.block_name));
            }
        }
        if self.es_version != 0 && is_ub {
            // ESSL 3.00 / 3.10 section 4.4.4/4.4.5: the layout qualifiers of uniform and buffer blocks and their members.
            let mut block_ids: Vec<&str> = vec!["shared", "packed", "std140", "row_major", "column_major"];
            if self.es_version >= 310 {
                block_ids.extend(["binding", "std430"]);
            }
            for l in &q.layout {
                if !block_ids.contains(&l.name.as_str()) {
                    return self.fail(d.line, format!("'{}': invalid layout qualifier for a {storage_s} block", l.name));
                }
            }
            for m in &d.members {
                for l in &m.quals.layout {
                    if l.name != "row_major" && l.name != "column_major" {
                        return self.fail(d.line, format!("'{}': invalid layout qualifier for a block member", l.name));
                    }
                }
            }
            if self.block_names.contains(&d.block_name) && self.unit_index == 0 {
                return self.fail(d.line, format!("block name '{}' is already declared", d.block_name));
            }
        }
        // Block and instance names cannot start with gl_, nor reuse a global name (GLSL 4.60 sections 3.7, 4.3.9).
        let inst_gl = d.instance_name.as_deref().is_some_and(|n| n.starts_with("gl_"));
        if d.block_name.starts_with("gl_") || inst_gl {
            let shown = if inst_gl { d.instance_name.clone().unwrap_or_default() } else { d.block_name.clone() };
            return self.fail(d.line, format!("'{shown}': identifiers starting with 'gl_' are reserved"));
        }
        if self.unit_index == 0 || !self.block_sigs.contains_key(&format!("{storage_s}:{}", d.block_name)) {
            let g = self.scopes[0].syms.contains_key(&d.block_name);
            if g || self.structs.contains_key(&d.block_name) {
                return self.fail(d.line, format!("block name '{}' is already used at global scope", d.block_name));
            }
        }
        if (storage == Some(StorageQualifier::In) && self.stage == ShaderStage::Vertex)
            || (storage == Some(StorageQualifier::Out) && self.stage == ShaderStage::Fragment)
        {
            return self.fail(
                d.line,
                format!("{} shader {} cannot be interface blocks", self.stage.as_str(), if storage == Some(StorageQualifier::In) { "inputs" } else { "outputs" }),
            );
        }
        for m in &d.members {
            if is_io && RE_OPAQUE_MEMBER.is_match(&m.ty.name) {
                return self.fail(d.line, "opaque types are not allowed in interface blocks");
            }
            if let Some(ms) = m.quals.storage {
                // ('shared' on a buffer block member is ignored, as Mesa does: piglit nv_shader_atomic_int64 ssbo-atomicMax-int.)
                if Some(ms) != storage && !(ms == StorageQualifier::Shared && storage == Some(StorageQualifier::Buffer) && self.es_version == 0) {
                    return self.fail(d.line, format!("block member qualifier '{}' does not match the block's '{storage_s}'", ms.as_str()));
                }
            }
            // GLSL 1.40+ / ESSL: no structure definitions in blocks. GLSL 1.10 / 1.20 shaders using
            // ARB_uniform_buffer_object may define them (piglit arb_uniform_buffer_object-rendering-array).
            if m.ty.struct_def.is_some() && (self.es_version != 0 || self.version >= 140) {
                return self.fail(d.line, "structures cannot be defined inside blocks");
            }
            for x in &m.declarators {
                if x.name.starts_with("gl_") {
                    return self.fail(x.line, format!("'{}': identifiers starting with 'gl_' are reserved", x.name));
                }
            }
            if is_io && leaf_scalar_of_spec(&m.ty.name) == "bool" {
                return self.fail(d.line, "bool shader inputs/outputs are not allowed");
            }
        }
        self.block_names.insert(d.block_name.clone());
        self.declaring_block = d.block_name.clone();
        if self.shared_block(d, d.line)? {
            return Ok(());
        }
        if is_io {
            return self.interface_block(d);
        }
        let is_ssbo = storage == Some(StorageQualifier::Buffer);
        if !q.memory.is_empty() && !is_ssbo {
            return self.fail(
                d.line,
                format!("memory qualifier '{}' is only allowed on images and buffer variables", q.memory.iter().next().cloned().unwrap_or_default()),
            );
        }
        let mut layout = if is_ssbo { self.default_ssbo_layout } else { self.default_ubo_layout };
        if self.has_layout(q, "std430") {
            layout = BlockLayout::Std430;
        }
        if self.has_layout(q, "std140") || self.has_layout(q, "shared") || self.has_layout(q, "packed") {
            layout = BlockLayout::Std140;
        }
        if !is_ssbo && layout == BlockLayout::Std430 {
            return self.fail(d.line, "std430 is not allowed for uniform blocks");
        }
        let layout_hook = self.opts.hooks.as_ref().and_then(|h| h.block_layout.clone());
        if let Some(hook) = layout_hook {
            for l in &q.layout {
                if !["shared", "packed", "std140", "std430"].contains(&l.name.as_str()) {
                    continue;
                }
                if let Some(msg) = hook(&l.name, if is_ssbo { "buffer" } else { "uniform" }, self.es_version) {
                    return self.fail(d.line, msg);
                }
            }
        }
        let binding = self.layout_value(q, "binding")?.value();
        let mut count_total: i64 = 1;
        for e in &d.instance_dims {
            let f = match e {
                Some(e) => self.const_int(e, "block array size")?.max(1),
                None => 1,
            };
            count_total = count_total.saturating_mul(f);
        }
        self.check_binding(binding, count_total, if is_ssbo { BindingKind::Ssbo } else { BindingKind::Ubo }, d.line)?;
        let mut members: Vec<BlockMem> = Vec::new();
        let block_row_major = self
            .major_qualifier(q)
            .unwrap_or(if is_ssbo { self.default_ssbo_row_major } else { self.default_ubo_row_major });
        // offset / align need std140 or std430: an explicit one, else the default layout (shared unless declared).
        let explicit_layout: Option<String> =
            q.layout.iter().rev().find(|l| ["packed", "shared", "std140", "std430"].contains(&l.name.as_str())).map(|l| l.name.clone());
        let default_name = if is_ssbo { self.default_layout_names.buffer.clone() } else { self.default_layout_names.uniform.clone() };
        let packed_or_shared = {
            let n = explicit_layout.unwrap_or(default_name);
            n == "packed" || n == "shared"
        };
        let block_align = self.layout_value(q, "align")?.value();
        if let Some(ba) = block_align {
            if packed_or_shared {
                return self.fail(d.line, "offset and align qualifiers require a std140 or std430 block");
            }
            if not_pow2(ba) {
                return self.fail(d.line, "layout(align) must be a positive power of two");
            }
        }
        let n_members = d.members.len();
        for (mi, m) in d.members.iter().enumerate() {
            for (di, decl) in m.declarators.iter().enumerate() {
                let rt = self.resolve_type(&m.ty, &decl.array_dims, None)?;
                let t = with_matrix_major(&rt, self.major_qualifier(&m.quals).unwrap_or(block_row_major));
                self.check_memory_qualifiers(&m.quals, &t, if is_ssbo { QualWhere::Buffer } else { QualWhere::Member }, decl.line)?;
                // Block layout and binding qualifiers apply to whole blocks, not members (GLSL 4.60 section 4.4.5).
                if let Some(bad) = m.quals.layout.iter().find(|l| ["std140", "std430", "shared", "packed", "binding"].contains(&l.name.as_str())) {
                    return self.fail(decl.line, format!("layout({}) cannot qualify a block member", bad.name));
                }
                if is_ssbo {
                    let mut mem: IndexSet<String> = q.memory.clone();
                    mem.extend(m.quals.memory.iter().cloned());
                    if mem.contains("readonly") || mem.contains("writeonly") {
                        self.buffer_member_memory.insert(format!("{}.{}", d.instance_name.as_deref().unwrap_or(""), decl.name), mem);
                    }
                }
                self.check_aux_qualifiers(&m.quals, QualWhere::Member, Some(storage_s), decl.line)?;
                if contains_opaque(&t) {
                    return self.fail(decl.line, "opaque types are not allowed in blocks");
                }
                let last_member = mi == n_members - 1 && di == m.declarators.len() - 1;
                if let GType::Array(of, n) = &t {
                    if *n < 0 && (!is_ssbo || !last_member) {
                        // ESSL: only the last member of a buffer block can be unsized (no implicit sizing of block members).
                        if self.es_version != 0 {
                            return self.fail(decl.line, format!("'{}': only the last member of a buffer block can be an unsized array", decl.name));
                        }
                        // Implicitly sized array (desktop GLSL): sized by the largest constant index used.
                        let n = self.implicit_array_size(&decl.name, d.instance_name.as_deref().unwrap_or(""));
                        if n > 0 {
                            members.push(BlockMem { name: decl.name.clone(), ty: GType::Array(of.clone(), n), offset: None, align: None, atomic: false, coherent: false, prec: None });
                            continue;
                        }
                        // A uniform block member that is never indexed: one element (VK-GL-CTS arrays_of_arrays_gl
                        // InteractionUniformBuffers3 declares `float[][2][2][2] m;` in a uniform block and expects a link).
                        if !is_ssbo && n == 0 {
                            members.push(BlockMem { name: decl.name.clone(), ty: GType::Array(of.clone(), 1), offset: None, align: None, atomic: false, coherent: false, prec: None });
                            continue;
                        }
                        // Never indexed, or indexed with a non-constant expression: a link error (the shader compiles, as Mesa).
                        self.defer_link_error(&format!(
                            "'{}': only the last member of a buffer block can be an unsized array (it is {})",
                            decl.name,
                            if n < 0 { "indexed with a non-constant expression" } else { "never indexed" }
                        ));
                        members.push(BlockMem { name: decl.name.clone(), ty: GType::Array(of.clone(), 1), offset: None, align: None, atomic: false, coherent: false, prec: None });
                        continue;
                    }
                }
                let off = self.layout_value(&m.quals, "offset")?.value();
                let al = match self.layout_value(&m.quals, "align")?.value() {
                    Some(a) => Some(a),
                    None => block_align,
                };
                if (off.is_some() || self.has_layout(&m.quals, "align")) && packed_or_shared {
                    return self.fail(decl.line, "offset and align qualifiers require a std140 or std430 block");
                }
                if let Some(al) = al {
                    if not_pow2(al) {
                        return self.fail(decl.line, "layout(align) must be a positive power of two");
                    }
                }
                let atomic = self.atomic_target(&decl.name, &t)
                    || d.instance_name.as_deref().is_some_and(|inst| !inst.is_empty() && self.atomic_names.contains(&format!("{inst}.{}", decl.name)));
                // coherent / volatile members written by the stage: accessed as 32-bit atomic words (every type, std140 padding
                // kept), so their stores are visible to the other invocations of the draw / dispatch (GLSL 4.60 §4.10).
                let coherent_q = ["coherent", "volatile"].iter().any(|x| q.memory.contains(*x) || m.quals.memory.contains(*x))
                    && !q.memory.contains("readonly")
                    && !m.quals.memory.contains("readonly");
                let coherent = is_ssbo
                    && coherent_q
                    && !atomic
                    && (self.written_roots.contains(&decl.name)
                        || self.written_root_prefix(&format!("{}.", decl.name))
                        || d.instance_name.as_deref().is_some_and(|inst| {
                            !inst.is_empty() && (self.written_roots.contains(&format!("{inst}.{}", decl.name)) || self.written_roots.contains(inst))
                        })
                        // (A member of the same name written in another coherent block: the blocks may be bound to one buffer
                        // range, sharing one binding, so their WGSL types must agree.)
                        || self.coherent_written_member(&decl.name, d));
                if coherent && self.calls_memory_barrier && !self.layout.fence {
                    self.layout.fence = true;
                    self.uses_default_block = true;
                }
                members.push(BlockMem {
                    name: decl.name.clone(),
                    ty: t,
                    offset: off,
                    align: al,
                    atomic: is_ssbo && atomic,
                    coherent,
                    prec: m.quals.precision.clone().or_else(|| m.ty.precision.clone()),
                });
            }
        }
        let struct_name = self.fresh(&format!("{}_block", sanitize(&d.block_name)));
        let members_in: Vec<BlockMemberIn> = members
            .iter()
            .map(|m| {
                let mut b = BlockMemberIn::new(m.name.clone(), m.ty.clone());
                b.offset = m.offset;
                b.align = m.align;
                b.atomic = m.atomic;
                b.coherent = m.coherent;
                b
            })
            .collect();
        let built = match self.layout.block_struct(&struct_name, &members_in, layout, 0) {
            Ok(b) => b,
            Err(e) => return self.fail(d.line, e.message),
        };
        self.struct_defs.push(built.text.clone());
        // Arrays (of arrays) of blocks: one block per element, named `Block[i][j]` (innermost dimension fastest).
        let mut dims: Vec<i64> = Vec::new();
        for e in &d.instance_dims {
            match e {
                Some(e) => dims.push(self.const_int(e, "block array size")?),
                None => return Err(CompileError::internal("Cannot read properties of null (reading 'line')")),
            }
        }
        let count: i64 = dims.iter().fold(1i64, |a, n| a.saturating_mul(*n));
        if count > MAX_RESOURCE_ELEMENTS {
            return self.fail(d.line, format!("'{}': {count} block array elements exceed the supported maximum ({MAX_RESOURCE_ELEMENTS})", d.block_name));
        }
        let suffix = |mut i: i64| -> String {
            let mut r = String::new();
            for k in (0..dims.len()).rev() {
                r = format!("[{}]{r}", i % dims[k]);
                i = i.div_euclid(dims[k]);
            }
            r
        };
        let readonly = q.memory.contains("readonly");
        let mut vars: Vec<Rc<RefCell<BlockResource>>> = Vec::new();
        for i in 0..count {
            let wgsl_var = self.fresh(&format!(
                "{}{}",
                sanitize(d.instance_name.as_deref().unwrap_or(&d.block_name)),
                if !d.instance_dims.is_empty() { format!("_{i}") } else { String::new() }
            ));
            let layout_name = q
                .layout
                .iter()
                .find(|x| ["shared", "packed", "std140", "std430"].contains(&x.name.as_str()))
                .map(|x| x.name.clone())
                .unwrap_or_else(|| if is_ssbo { self.default_layout_names.buffer.clone() } else { self.default_layout_names.uniform.clone() });
            let row_major = q.layout.iter().rev().find(|x| x.name == "row_major" || x.name == "column_major").map(|x| x.name == "row_major").unwrap_or(false);
            let mut res_members: Vec<BlockResMember> = Vec::new();
            for (k, m) in built.members.iter().enumerate() {
                let precision = if self.es_version != 0 { self.precision_of(members[k].prec.as_deref(), &m.ty) } else { None };
                res_members.push(BlockResMember { name: m.name.clone(), ty: m.ty.clone(), offset: m.offset, precision });
            }
            let mut res = BlockResource {
                kind: if is_ssbo { BlockKind::Ssbo } else { BlockKind::Ubo },
                block_name: if !d.instance_dims.is_empty() { format!("{}{}", d.block_name, suffix(i)) } else { d.block_name.clone() },
                instance_name: d.instance_name.clone().unwrap_or_default(),
                wgsl_var,
                struct_name: struct_name.clone(),
                binding: binding.map(|b| b + i),
                layout,
                layout_name: Some(layout_name),
                row_major,
                size: built.size,
                members: res_members,
                readonly,
                written: members.iter().any(|m| m.coherent),
                data_size: None,
                raw: false,
            };
            // GL_BUFFER_DATA_SIZE counts an unsized last member as one element (GL 4.6 section 7.3.1.1).
            if let Some(last) = built.members.last() {
                if let (true, GType::Array(of, n)) = (is_ssbo, &last.ty) {
                    if *n < 0 {
                        let one = layout_of(&GType::Array(of.clone(), 1), layout)?.size;
                        res.data_size = Some(built.size.max(last.offset + one));
                    }
                }
            }
            let res = Rc::new(RefCell::new(res));
            self.blocks.push(res.clone());
            vars.push(res);
        }
        let block_type = Rc::new(StructType {
            name: d.block_name.clone(),
            fields: members.iter().map(|m| StructField { name: m.name.clone(), ty: m.ty.clone(), precision: None }).collect(),
        });
        let block_rep = if built.raw {
            let mut r = RawRep::new(GType::Struct(block_type.clone()), layout, 0);
            r.wrap = true;
            r.offsets = Some(built.members.iter().map(|m| m.offset).collect());
            MemRep::Raw(r)
        } else {
            MemRep::Struct {
                t: block_type.clone(),
                wgsl: struct_name.clone(),
                fields: Rc::new(built.members.iter().map(|m| MemField { name: m.name.clone(), rep: m.rep.clone() }).collect()),
            }
        };
        if let Some(inst) = &d.instance_name {
            if !d.instance_dims.is_empty() {
                let mut arr_t = GType::Struct(block_type.clone());
                for k in (0..dims.len()).rev() {
                    arr_t = GType::array(arr_t, dims[k]);
                }
                let mut sym = VarSym::new(inst.clone(), arr_t, Storage::Block, "");
                sym.rep = Some(block_rep);
                sym.readonly = !is_ssbo || readonly;
                sym.block_array = Some(vars);
                self.declare(inst, Sym::Var(sym.into_ref()), d.line)?;
            } else {
                let mut sym = VarSym::new(inst.clone(), GType::Struct(block_type.clone()), Storage::Block, vars[0].borrow().wgsl_var.clone());
                sym.rep = Some(block_rep);
                sym.readonly = !is_ssbo || readonly;
                sym.block = Some(vars[0].clone());
                sym.use_keys = Some(vec![format!("block:{}", d.block_name)]);
                self.declare(inst, Sym::Var(sym.into_ref()), d.line)?;
            }
        } else {
            for m in &built.members {
                let mut sym = VarSym::new(m.name.clone(), m.ty.clone(), Storage::BlockMember, format!("{}.{}", vars[0].borrow().wgsl_var, m.wgsl_name));
                sym.rep = Some(m.rep.clone());
                sym.readonly = !is_ssbo || readonly;
                sym.block = Some(vars[0].clone());
                sym.use_keys = Some(vec![format!("block:{}", d.block_name)]);
                self.declare(&m.name, Sym::Var(sym.into_ref()), d.line)?;
            }
        }
        Ok(())
    }

    pub(crate) fn interface_block(&mut self, d: &BlockDecl) -> Result<()> {
        let dir = if d.quals.storage == Some(StorageQualifier::In) { Dir::In } else { Dir::Out };
        let stage = self.stage;
        let gs_array = (stage == ShaderStage::Geometry && dir == Dir::In)
            || ((stage == ShaderStage::TessControl || (stage == ShaderStage::TessEvaluation && dir == Dir::In)) && !d.quals.patch);
        // Implicitly sized member arrays (`float a[];`) take the size of the largest constant index used.
        let mut mapped: Vec<MemberDecl> = Vec::new();
        for m0 in &d.members {
            // `float[] a`: move unsized dimensions of the type into the declarators (type dimensions are inner).
            let type_dims = &m0.ty.array_dims;
            let mut m = m0.clone();
            if type_dims.iter().any(|dim| dim.is_none()) {
                m.ty.array_dims = Vec::new();
                for x in m.declarators.iter_mut() {
                    x.array_dims.extend(type_dims.iter().cloned());
                }
            }
            let mut decls = Vec::new();
            for x in &m.declarators {
                // The outermost dimension may be unsized (`a[]` or `a[][3]`).
                let Some(ui) = x.array_dims.iter().position(|dim| dim.is_none()) else {
                    decls.push(x.clone());
                    continue;
                };
                // Never indexed: one element (as Mesa sizes unused implicit arrays).
                let n0 = self.implicit_array_size(&x.name, d.instance_name.as_deref().unwrap_or(""));
                if n0 < 0 {
                    decls.push(x.clone());
                    continue;
                }
                let n = n0.max(1);
                // Still implicitly sized for assignments and length() (GLSL 4.60 section 4.1.9).
                if let Some(inst) = &d.instance_name {
                    self.implicit_members.insert(format!("{inst}.{}", x.name));
                } else {
                    self.implicit_arrays.insert(x.name.clone());
                }
                let size = Expr::new(x.line, ExprKind::IntLit { value: n, unsigned: false, big: None });
                let mut x2 = x.clone();
                x2.array_dims = x.array_dims.iter().enumerate().map(|(k, dim)| if k == ui { Some(size.clone()) } else { dim.clone() }).collect();
                decls.push(x2);
            }
            m.declarators = decls;
            mapped.push(m);
        }
        // (kept alive: `declare_struct` records the identity of the member list by address)
        let members_rc = Rc::new(mapped);
        self.keep_members.push(members_rc.clone());
        let members: &[MemberDecl] = &members_rc;
        // Arrays (of arrays) of blocks other than the per-vertex dimension: one set of members per element,
        // `Block[i][j].member` (innermost dimension fastest).
        let inner_src: &[Option<Expr>] = if gs_array { d.instance_dims.get(1..).unwrap_or(&[]) } else { &d.instance_dims };
        let mut inner_dims: Vec<i64> = Vec::new();
        for e in inner_src {
            inner_dims.push(match e {
                Some(e) => self.const_int(e, "block array size")?,
                None => -1,
            });
        }
        if inner_dims.iter().any(|n| *n < 0) {
            return self.fail(d.line, "interface block arrays must be sized");
        }
        let block_count: i64 = if inner_dims.is_empty() { 0 } else { inner_dims.iter().fold(1i64, |a, n| a.saturating_mul(*n)) };
        if block_count > MAX_RESOURCE_ELEMENTS {
            return self.fail(d.line, format!("'{}': {block_count} block array elements exceed the supported maximum ({MAX_RESOURCE_ELEMENTS})", d.block_name));
        }
        let elem_suffix = |mut e: i64| -> String {
            let mut r = String::new();
            for k in (0..inner_dims.len()).rev() {
                r = format!("[{}]{r}", e % inner_dims[k]);
                e = e.div_euclid(inner_dims[k]);
            }
            r
        };
        // ARB_enhanced_layouts: no component qualifier on a block; no member locations in an array of blocks.
        if self.has_layout(&d.quals, "component") {
            return self.fail(d.line, "layout(component) cannot qualify a block");
        }
        if block_count != 0 && members.iter().any(|m| self.has_layout(&m.quals, "location")) {
            return self.fail(d.line, "members of an array of blocks cannot have locations");
        }
        // Without a block location, either all or none of the members have locations (GLSL 4.60 section 4.4.1).
        if !self.has_layout(&d.quals, "location") {
            let with_loc = members.iter().filter(|m| self.has_layout(&m.quals, "location")).count();
            if with_loc != 0 && with_loc != members.len() {
                return self.fail(d.line, "either all or none of the members of a block without a location must have locations");
            }
        }
        if gs_array && (d.instance_name.is_none() || d.instance_dims.is_empty()) {
            return self.fail(d.line, "geometry shader input blocks must be arrays");
        }
        let mut loc: Option<i64> = self.layout_value(&d.quals, "location")?.value();
        let mut fields: Vec<(String, GType)> = Vec::new();
        let mut member_quals: Vec<Qualifiers> = Vec::new();
        let mut member_prec: Vec<Option<String>> = Vec::new();
        let xfb_block = d.quals.layout.iter().any(|l| l.name.starts_with("xfb_"))
            || members.iter().any(|m| m.quals.layout.iter().any(|l| l.name.starts_with("xfb_")));
        let mut xfb_buffer: i64 = 0;
        let mut xfb_next: Option<i64> = None;
        let mut block_xfb_offset = false;
        // Captured members (index in `fields`): buffer and offset.
        let mut xfb_members: Vec<(usize, i64, i64)> = Vec::new();
        if xfb_block {
            if dir != Dir::Out {
                return self.fail(d.line, "transform feedback layout qualifiers only apply to outputs");
            }
            xfb_buffer = self.xfb_buffer_of(&d.quals, d.line, None)?;
            self.xfb_stride(xfb_buffer, &d.quals, d.line)?;
            xfb_next = self.layout_value(&d.quals, "xfb_offset")?.value();
            block_xfb_offset = xfb_next.is_some();
        }
        for m in members {
            for decl in &m.declarators {
                let t = self.resolve_type(&m.ty, &decl.array_dims, None)?;
                self.check_memory_qualifiers(&m.quals, &t, QualWhere::Member, decl.line)?;
                self.check_aux_qualifiers(&m.quals, QualWhere::Member, Some(dir.as_str()), decl.line)?;
                let has_loc = self.has_layout(&m.quals, "location") || self.has_layout(&d.quals, "location");
                self.check_component(&m.quals, &t, has_loc, decl.line)?;
                if xfb_block {
                    // Members capture into the block's buffer; a block xfb_offset lays the members out in order.
                    if let Some(b) = self.layout_value(&m.quals, "xfb_buffer")?.value() {
                        if b != xfb_buffer {
                            return self.fail(decl.line, format!("block member '{}' must use the block's xfb_buffer", decl.name));
                        }
                    }
                    self.xfb_stride(xfb_buffer, &m.quals, decl.line)?;
                    let mo = self.layout_value(&m.quals, "xfb_offset")?.value();
                    // Members without xfb_offset are captured only when the block has one (laid out in order).
                    let off = match mo {
                        Some(o) => Some(o),
                        None => {
                            if block_xfb_offset {
                                xfb_next
                            } else {
                                None
                            }
                        }
                    };
                    if let Some(off) = off {
                        xfb_next = Some(self.xfb_capture(xfb_buffer, off, &t, &decl.name, decl.line)?);
                        xfb_members.push((fields.len(), xfb_buffer, off));
                    }
                }
                let ms = self.layout_value(&m.quals, "stream")?.value();
                let bs = self.layout_value(&d.quals, "stream")?.value().unwrap_or(0);
                if let Some(ms) = ms {
                    if ms != bs {
                        return self.fail(decl.line, format!("the stream of block member '{}' differs from its block's", decl.name));
                    }
                }
                self.check_flat(dir, m.quals.interpolation.or(d.quals.interpolation), &t, &decl.name, decl.line)?;
                let prec = if self.es_version != 0 {
                    let explicit = m.quals.precision.clone().or_else(|| m.ty.precision.clone());
                    self.precision_of(explicit.as_deref(), &t)
                } else {
                    None
                };
                fields.push((decl.name.clone(), t));
                member_quals.push(m.quals.clone());
                member_prec.push(prec);
            }
        }
        let mut xfb_span: i64 = 0;
        if !xfb_members.is_empty() {
            let mut lo = i64::MAX;
            let mut hi = i64::MIN;
            for (k, _, off) in &xfb_members {
                lo = lo.min(*off);
                hi = hi.max(*off + self.xfb_size(&fields[*k].1));
            }
            xfb_span = hi - lo;
        }
        let mk_info_quals = |mq: &Qualifiers, with_sample: bool| -> Qualifiers {
            let mut r = mq.clone();
            r.interpolation = mq.interpolation.or(d.quals.interpolation);
            if with_sample {
                r.centroid = mq.centroid || d.quals.centroid;
                r.sample = mq.sample || d.quals.sample;
            }
            r
        };
        if let Some(inst) = &d.instance_name {
            let st = self.declare_struct(&format!("{}_{}", d.block_name, dir.as_str()), members, d.line)?;
            let code = self.names.borrow_mut().ident(inst);
            let mut vt = GType::Struct(st);
            for k in (0..inner_dims.len()).rev() {
                vt = GType::array(vt, inner_dims[k]);
            }
            if gs_array && stage == ShaderStage::TessControl && dir == Dir::Out {
                self.tcs_out_instances.insert(inst.clone());
            }
            if gs_array {
                let dflt = if stage == ShaderStage::TessControl && dir == Dir::Out { self.tess.out_vertices } else { MAX_PATCH_VERTICES };
                let n0 = match d.instance_dims.first() {
                    Some(Some(e)) => self.const_int(e, "array size")?,
                    _ => -1,
                };
                if dir == Dir::In && stage != ShaderStage::Geometry {
                    self.check_patch_input_size(n0, inst)?;
                }
                let n = if stage == ShaderStage::Geometry {
                    self.gs_input_size(n0, inst, d.line)?
                } else if n0 >= 0 {
                    n0
                } else {
                    dflt
                };
                vt = GType::array(vt, n);
            }
            let space = if stage == ShaderStage::TessControl && dir == Dir::Out { "workgroup" } else { "private" };
            let wt = self.wgsl_type(&vt)?;
            self.globals.push(format!("var<{space}> {code}: {wt};"));
            let mut sym = VarSym::new(inst.clone(), vt.clone(), if dir == Dir::In { Storage::Input } else { Storage::Output }, code.clone());
            sym.readonly = dir == Dir::In;
            self.declare(inst, Sym::Var(sym.into_ref()), d.line)?;
            for e in 0..block_count.max(1) {
                let elem = if block_count != 0 { elem_suffix(e) } else { String::new() };
                for (i, f) in fields.iter().enumerate() {
                    let mloc = self.layout_value(&member_quals[i], "location")?.value();
                    let location = if e == 0 { mloc.or(loc) } else { loc };
                    let accessor = if gs_array {
                        format!("{code}[$k]{elem}.{}", wgsl_field_name(&f.0))
                    } else {
                        format!("{code}{elem}.{}", wgsl_field_name(&f.0))
                    };
                    let mut iv = InterfaceVar::new(
                        format!("{}{elem}.{}", d.block_name, f.0),
                        f.1.clone(),
                        location,
                        accessor,
                        super::stage_types::InterpolationKind::Perspective,
                    );
                    iv.per_vertex = gs_array;
                    iv.patch = d.quals.patch;
                    if let Some(c) = self.layout_value(&member_quals[i], "component")?.value() {
                        if c != 0 {
                            iv.component = Some(c);
                        }
                    }
                    if gs_array {
                        if let GType::Array(_, n) = &vt {
                            iv.vertex_count = Some(*n);
                        }
                    }
                    if let Some(p) = &member_prec[i] {
                        if !p.is_empty() {
                            iv.precision = Some(p.clone());
                        }
                    }
                    if stage == ShaderStage::Geometry && dir == Dir::Out {
                        iv.stream = Some(self.out_stream(&[Some(&member_quals[i]), Some(&d.quals)])?);
                    }
                    let info = self.interpolation_of(&mk_info_quals(&member_quals[i], true), &f.1)?;
                    iv.interpolation = info.interpolation;
                    iv.sampling = info.sampling;
                    iv.aux_qual = info.aux_qual;
                    if loc.is_some() {
                        let base = if e == 0 { mloc.or(loc) } else { loc };
                        loc = base.map(|b| b + location_count(&f.1));
                    }
                    let acc = iv.accessor.clone();
                    let stream = iv.stream.unwrap_or(0);
                    let iv = iv.into_ref();
                    if dir == Dir::In {
                        self.inputs.push(iv);
                    } else {
                        self.outputs.push(iv);
                    }
                    if let Some((_, xbuf, xoff)) = xfb_members.iter().find(|(k, _, _)| *k == i) {
                        if !gs_array {
                            // Arrays of blocks: the elements follow each other in the buffer (each the span of the captured members).
                            let offset = xoff + e * xfb_span;
                            if e > 0 {
                                self.xfb_capture(*xbuf, offset, &f.1, &format!("{}{elem}.{}", d.block_name, f.0), d.line)?;
                            }
                            self.xfb_decls.push(XfbDecl {
                                name: format!("{}{elem}.{}", d.block_name, f.0),
                                acc,
                                ty: f.1.clone(),
                                buffer: *xbuf,
                                offset,
                                stream,
                            });
                        }
                    }
                }
            }
        } else {
            for (i, f) in fields.iter().enumerate() {
                let code = self.names.borrow_mut().ident(&f.0);
                let wt = self.wgsl_type(&f.1)?;
                self.globals.push(format!("var<private> {code}: {wt};"));
                let mloc = self.layout_value(&member_quals[i], "location")?.value();
                let location = mloc.or(loc);
                let mut iv = InterfaceVar::new(
                    format!("{}.{}", d.block_name, f.0),
                    f.1.clone(),
                    location,
                    code.clone(),
                    super::stage_types::InterpolationKind::Perspective,
                );
                iv.anonymous_block = true;
                if let Some(p) = &member_prec[i] {
                    if !p.is_empty() {
                        iv.precision = Some(p.clone());
                    }
                }
                if d.quals.patch {
                    iv.patch = true;
                }
                if let Some(c) = self.layout_value(&member_quals[i], "component")?.value() {
                    if c != 0 {
                        iv.component = Some(c);
                    }
                }
                if stage == ShaderStage::Geometry && dir == Dir::Out {
                    iv.stream = Some(self.out_stream(&[Some(&member_quals[i]), Some(&d.quals)])?);
                }
                let info = self.interpolation_of(&mk_info_quals(&member_quals[i], false), &f.1)?;
                iv.interpolation = info.interpolation;
                iv.sampling = info.sampling;
                iv.aux_qual = info.aux_qual;
                if loc.is_some() {
                    loc = mloc.or(loc).map(|b| b + location_count(&f.1));
                }
                let stream = iv.stream.unwrap_or(0);
                let iv = iv.into_ref();
                if dir == Dir::In {
                    self.inputs.push(iv);
                } else {
                    self.outputs.push(iv);
                }
                if let Some((_, xbuf, xoff)) = xfb_members.iter().find(|(k, _, _)| *k == i) {
                    self.xfb_decls.push(XfbDecl { name: f.0.clone(), acc: code.clone(), ty: f.1.clone(), buffer: *xbuf, offset: *xoff, stream });
                }
                let mut sym = VarSym::new(f.0.clone(), f.1.clone(), if dir == Dir::In { Storage::Input } else { Storage::Output }, code);
                sym.readonly = dir == Dir::In;
                self.declare(&f.0, Sym::Var(sym.into_ref()), d.line)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::not_pow2;

    #[test]
    fn align_power_of_two_check() {
        for ok in [1, 2, 4, 8, 16, 1 << 20] {
            assert!(!not_pow2(ok), "{ok}");
        }
        for bad in [0, -4, 3, 6, 12] {
            assert!(not_pow2(bad), "{bad}");
        }
    }
}
