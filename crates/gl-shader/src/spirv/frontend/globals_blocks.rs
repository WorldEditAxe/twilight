//! Globals and resources: blocks, uniform constants and opaque handles. Ports `src/spirv/frontend/globals.ts`
//! (second half).
use std::cell::RefCell;
use std::rc::Rc;

use crate::consteval::{ConstScalar, ConstVal};
use crate::error::CompileError;
use crate::image_codec::{native_image_access, ImageAccess, StorageCaps};
use crate::layout::Layout;
use crate::spirv::spirv::{image_format_name, Decoration, Dim, StorageClass as SC};
use crate::translator::stage_types::{
    BlockKind, BlockResMember, BlockResource, DefaultUniformDecl, DescriptorEntry, DescriptorKind, ImageAccessKind, ImageResource, PushBlock,
    SamplerResource, SpirvEnv,
};
use crate::translator::symbols::Handle;
use crate::translator::util::image_format;
use crate::types::{round_up, BlockLayout, GType, MatrixType};

use super::base::SpirvFrontend;
use super::ir::*;
use super::memory::Idx;

struct BlockCtx {
    dims: Vec<i64>,
    flat: i64,
    struct_id: u32,
    is_ssbo: bool,
    block_name: String,
    instance_name: String,
    var_base: String,
    struct_name: String,
    binding: Option<i64>,
    /// Vulkan environment: the descriptor set, and whether this is the push constant block (not a descriptor).
    set: u32,
    push: bool,
    size: i64,
    members: Vec<BlockResMember>,
    readonly: bool,
    data_size: Option<i64>,
    rep: RepRef,
    /// A raw word-array block (see `raw.rs`).
    raw: bool,
    /// The block's type has atomic members.
    atomic: bool,
    /// The block is the memory of a tensor (see `tensors.rs`): a descriptor of its own kind, no variable pointer.
    tensor: bool,
}

/// Whether a stored representation holds atomics.
fn rep_has_atomic(r: &Rep) -> bool {
    match r {
        Rep::Atomic { .. } => true,
        Rep::Arr { elem, .. } => rep_has_atomic(elem),
        Rep::Struct { fields, .. } => fields.iter().any(|f| rep_has_atomic(f)),
        _ => false,
    }
}

impl SpirvFrontend {
    pub(crate) fn declare_block(&mut self, g: &Global) -> R<()> {
        if g.pointee == UNTYPED {
            return fail("an untyped variable of this storage class needs a data type");
        }
        // Arrays (of arrays) of blocks: one buffer binding per element, consecutive from the variable's binding.
        let mut dims: Vec<i64> = Vec::new();
        let mut struct_id = g.pointee;
        let mut t = self.t(struct_id)?;
        loop {
            match t {
                SType::Array { elem, len } => {
                    dims.push(len);
                    struct_id = elem;
                }
                SType::RuntimeArray { .. } => return fail("runtime-sized arrays of blocks are not supported"),
                _ => break,
            }
            t = self.t(struct_id)?;
        }
        let SType::Struct { members: smembers } = t else { return fail("uniform/storage variables must be blocks") };
        // Push constants are a read-only storage block (the embedder binds them; they are not a descriptor).
        let push = g.sc == SC::PushConstant;
        // VK_NV_push_constant_bank: the block is in a bank and may start at a byte of it; a block that does not start at the first
        // byte is raw (the accessor adds the offset).
        let bank = if push { self.deco0(g.id, Decoration::BankNV).or_else(|| self.deco0(struct_id, Decoration::BankNV)).unwrap_or(0) } else { 0 };
        let bank_offset = if push { i64::from(self.deco0(g.id, Decoration::MemberOffsetNV).unwrap_or(0)) } else { 0 };
        if push && self.push_blocks.iter().any(|p| p.bank == bank) {
            return fail(format!("two push constant blocks in bank {bank}"));
        }
        let is_ssbo = g.sc == SC::StorageBuffer || push || self.deco(struct_id, Decoration::BufferBlock).is_some();
        // Vulkan: a layout WGSL cannot express (8/16-bit members, scalar block layout, a std430 array in a uniform block) is
        // a raw array of words.
        let mut raw = self.env == SpirvEnv::Vulkan && (self.has_narrow_scalars(struct_id) || (!is_ssbo && !self.uniform_layout_ok(struct_id)?) || ((self.vp_mode || self.mm_ordered) && is_ssbo && !push) || ((self.features.robust_buffers || self.features.wide_indexing) && !push) || self.untyped_mode() || self.coopvec_mode() || self.raw_chain_mode() || (!is_ssbo && !push && self.uniform_stored_as_storage(g.id)) || bank_offset != 0);
        let laid = if raw {
            None
        } else {
            match self.explicit_laid(struct_id, None, false) {
                Ok(l) => Some(l),
                Err(_) if self.env == SpirvEnv::Vulkan => {
                    raw = true;
                    None
                }
                Err(e) => return Err(e),
            }
        };
        let binding = self.deco0(g.id, Decoration::Binding).map(|b| b as i64);
        let fns = self.field_names(struct_id)?;
        let member_names = self.member_names.get(&struct_id).cloned().unwrap_or_default();
        let all_non_writable = !smembers.is_empty() && (0..smembers.len()).all(|i| self.member_deco(struct_id, i, Decoration::NonWritable).is_some());
        let readonly = !is_ssbo || push || self.deco(g.id, Decoration::NonWritable).is_some() || all_non_writable;
        // SPIR-V blocks are matched between stages by binding, not by name (names are not reflected either).
        let block_name = match binding {
            Some(b) => format!("spv_{}_b{b}", if is_ssbo { "ssbo" } else { "ubo" }),
            None => match self.names.get(&struct_id) {
                Some(n) if !n.is_empty() => n.clone(),
                _ => format!("spv_block_{}", g.id),
            },
        };
        let mut members = Vec::new();
        for (i, m) in smembers.iter().enumerate() {
            let nm = match member_names.get(i).and_then(|x| x.as_deref()) {
                Some(n) if !n.is_empty() => n.to_string(),
                _ => fns[i].clone(),
            };
            let rm = self.member_deco(struct_id, i, Decoration::RowMajor).is_some();
            members.push(BlockResMember {
                name: nm,
                ty: self.block_gtype(*m, rm)?,
                offset: self.member_deco0(struct_id, i, Decoration::Offset).unwrap_or(0) as i64,
                precision: None,
            });
        }
        // GL_BUFFER_DATA_SIZE: the end of the last member (explicit array / matrix strides); uniform blocks round to 16.
        let data_size = if is_ssbo { None } else { Some(round_up(self.explicit_end(struct_id)?.max(4), 16)) };
        let mut ctx = BlockCtx {
            dims,
            flat: 0,
            struct_id,
            is_ssbo,
            block_name,
            instance_name: self.names.get(&g.id).cloned().unwrap_or_default(),
            var_base: self.var_name(g.id, "blk"),
            struct_name: laid.as_ref().map(|l| l.wgsl.clone()).unwrap_or_default(),
            binding,
            set: self.deco0(g.id, Decoration::DescriptorSet).unwrap_or(0),
            push,
            // A raw uniform block is an array of vec4 words; a raw storage block asks for one word.
            size: match &laid {
                // (WGSL binds a block with a runtime array up to its first element, rounded to the alignment of the block.)
                Some(l) => {
                    let last = smembers.len().saturating_sub(1);
                    let tail = match smembers.last().map(|m| (*m, self.t(*m))) {
                        Some((m, Ok(SType::RuntimeArray { .. }))) => {
                            let off = self.member_deco0(struct_id, last, Decoration::Offset).unwrap_or(0) as i64;
                            round_up(off + self.deco0(m, Decoration::ArrayStride).unwrap_or(0) as i64, l.align.max(1))
                        }
                        _ => 0,
                    };
                    l.size.max(4).max(tail)
                }
                None if is_ssbo => 4,
                None => round_up(self.explicit_end(struct_id)?.max(4), 16),
            },
            members,
            readonly,
            data_size,
            rep: laid.as_ref().map(|l| l.rep.clone()).unwrap_or_else(rep_nat),
            raw,
            atomic: false,
            tensor: false,
        };
        // WebGPU: a buffer holding atomics is read-write, whatever the module does with it.
        if rep_has_atomic(&ctx.rep) {
            ctx.atomic = true;
            ctx.readonly = false;
        }
        // Hostile array sizes: one block resource per element (the GLSL front end caps the same expansion).
        let elements = ctx.dims.iter().fold(1i64, |a, n| a.saturating_mul(*n));
        // (But a descriptor array of that length is valid: its buffers are read through the arena, see `bindless`.)
        if self.env == SpirvEnv::Vulkan && is_ssbo && elements >= crate::translator::stage_types::BINDLESS_ALWAYS_FROM {
            let (set, binding) = (self.deco0(g.id, Decoration::DescriptorSet).unwrap_or(0), self.deco0(g.id, Decoration::Binding).unwrap_or(0) as u32);
            self.descriptors.push(DescriptorEntry {
                set,
                binding,
                element: 0,
                count: elements.clamp(1, u32::MAX as i64) as u32,
                kind: DescriptorKind::StorageBuffer,
                var: String::new(),
                sampler_var: None,
                sampler_type: None,
                comparison: false,
                input_attachment_index: None,
            });
            self.uses_bindless = true;
            let mut p = Ptr::new(PKind::Handles, "", rep_nat(), g.pointee);
            p.handles = Some(vec![Handle { tex: super::bindless::table_name(set, binding, 'B'), smp: String::new(), layer: Some(super::bindless::BINDLESS_LAYER) }]);
            self.global_vals.insert(g.id, Val::Ptr(p));
            return Ok(());
        }
        if elements > crate::translator::util::MAX_RESOURCE_ELEMENTS {
            return fail(format!("'{}': {elements} block array elements exceed the supported maximum ({})", ctx.block_name, crate::translator::util::MAX_RESOURCE_ELEMENTS));
        }
        let mut p = self.build_block(&mut ctx, 0, "");
        if push {
            let size = self.explicit_end(struct_id)? + bank_offset;
            self.push_blocks.push(PushBlock { var: ctx.var_base.clone(), struct_name: ctx.struct_name.clone(), size, raw: ctx.raw, bank, offset: bank_offset });
        }
        // Types of the nested array levels.
        self.fix_block_types(&mut p, g.pointee)?;
        self.global_vals.insert(g.id, Val::Ptr(p));
        Ok(())
    }

    /// Whether `ty` is a tensor type or an array of them.
    pub(crate) fn is_tensor_type(&self, ty: u32) -> bool {
        let mut t = ty;
        // (A hostile chain of arrays is cut at the depth the type walkers allow.)
        for _ in 0..16 {
            match self.types.get(&t) {
                Some(SType::Tensor { .. }) => return true,
                Some(SType::Array { elem, .. }) => t = *elem,
                _ => return false,
            }
        }
        false
    }

    /// A tensor (SPV_ARM_tensors), or an array of them: for each, a raw block that holds the elements, next to a record of the
    /// sizes and strides of the tensor bound (`<var>_tdim(i)`, `<var>_tstr(i)`; see `tensors.rs`).
    fn declare_tensor(&mut self, g: &Global) -> R<()> {
        if self.env != SpirvEnv::Vulkan {
            return fail("tensors need the Vulkan environment");
        }
        let mut dims: Vec<i64> = Vec::new();
        let mut leaf = g.pointee;
        while let SType::Array { elem, len } = self.t(leaf)? {
            dims.push(len);
            leaf = elem;
        }
        let binding = self.deco0(g.id, Decoration::Binding).map(|b| b as i64);
        let elements = dims.iter().fold(1i64, |a, n| a.saturating_mul(*n));
        if elements > crate::translator::util::MAX_RESOURCE_ELEMENTS {
            return fail(format!("{elements} tensor array elements exceed the supported maximum ({})", crate::translator::util::MAX_RESOURCE_ELEMENTS));
        }
        let mut ctx = BlockCtx {
            dims,
            flat: 0,
            struct_id: leaf,
            is_ssbo: true,
            block_name: match binding {
                Some(b) => format!("spv_tensor_b{b}"),
                None => format!("spv_tensor_{}", g.id),
            },
            instance_name: self.names.get(&g.id).cloned().unwrap_or_default(),
            var_base: self.var_name(g.id, "tns"),
            struct_name: String::new(),
            binding,
            set: self.deco0(g.id, Decoration::DescriptorSet).unwrap_or(0),
            push: false,
            size: 4,
            members: Vec::new(),
            readonly: self.deco(g.id, Decoration::NonWritable).is_some(),
            data_size: None,
            rep: rep_nat(),
            raw: true,
            atomic: false,
            tensor: true,
        };
        let mut p = self.build_block(&mut ctx, 0, "");
        self.fix_block_types(&mut p, g.pointee)?;
        self.global_vals.insert(g.id, Val::Ptr(p));
        Ok(())
    }

    fn build_block(&mut self, ctx: &mut BlockCtx, level: usize, suffix: &str) -> Ptr {
        if level == ctx.dims.len() {
            let i = ctx.flat;
            ctx.flat += 1;
            let res = Rc::new(RefCell::new(BlockResource {
                kind: if ctx.is_ssbo { BlockKind::Ssbo } else { BlockKind::Ubo },
                block_name: format!("{}{suffix}", ctx.block_name),
                instance_name: ctx.instance_name.clone(),
                wgsl_var: format!("{}{}", ctx.var_base, if ctx.dims.is_empty() { String::new() } else { format!("_{i}") }),
                struct_name: ctx.struct_name.clone(),
                binding: ctx.binding.map(|b| b + i),
                layout: if ctx.is_ssbo { BlockLayout::Std430 } else { BlockLayout::Std140 },
                layout_name: None,
                row_major: false,
                size: ctx.size,
                members: ctx.members.clone(),
                readonly: ctx.readonly,
                written: ctx.atomic,
                data_size: ctx.data_size,
                raw: ctx.raw,
            }));
            self.blocks.push(res.clone());
            let wv = res.borrow().wgsl_var.clone();
            if self.vp_mode && ctx.raw && ctx.is_ssbo && !ctx.push && !ctx.tensor {
                self.vp_roots.push(wv.clone());
                self.vp_blocks.push(Some(res.clone()));
            }
            if self.env == SpirvEnv::Vulkan && !ctx.push {
                let count = ctx.dims.iter().fold(1i64, |a, n| a.saturating_mul(*n)).clamp(1, u32::MAX as i64) as u32;
                self.descriptors.push(DescriptorEntry {
                    set: ctx.set,
                    binding: ctx.binding.unwrap_or(0) as u32,
                    element: i as u32,
                    count,
                    kind: if ctx.tensor {
                        DescriptorKind::Tensor
                    } else if ctx.is_ssbo {
                        DescriptorKind::StorageBuffer
                    } else {
                        DescriptorKind::UniformBuffer
                    },
                    var: wv.clone(),
                    sampler_var: None,
                    sampler_type: None,
                    comparison: false,
                    input_attachment_index: None,
                });
            }
            let mut p = if ctx.raw {
                let mut p = Ptr::new(PKind::Raw, "", rep_nat(), ctx.struct_id);
                p.raw = Some(Box::new(RawPtr::root(&wv)));
                p
            } else {
                Ptr::reference(wv, ctx.rep.clone(), ctx.struct_id)
            };
            p.readonly = !ctx.is_ssbo;
            p.block = Some(res);
            return p;
        }
        let mut elems = Vec::new();
        for k in 0..ctx.dims[level] {
            elems.push(self.build_block(ctx, level + 1, &format!("{suffix}[{k}]")));
        }
        let mut p = Ptr::new(PKind::Members, "", rep_nat(), 0);
        p.members = Some(elems);
        p
    }

    fn fix_block_types(&self, q: &mut Ptr, ty: u32) -> R<()> {
        if q.kind != PKind::Members {
            return Ok(());
        }
        q.ty = ty;
        let SType::Array { elem, .. } = self.t(ty)? else { return Err(CompileError::internal("Cannot read properties of undefined (reading 'elem')")) };
        if let Some(ms) = q.members.as_mut() {
            for m in ms.iter_mut() {
                self.fix_block_types(m, elem)?;
            }
        }
        Ok(())
    }

    /// GLSL type of a block member: matrices carry their RowMajor decoration (reflection).
    pub(crate) fn block_gtype(&mut self, ty: u32, row_major: bool) -> R<GType> {
        self.enter()?;
        let r = self.block_gtype_inner(ty, row_major);
        self.leave();
        r
    }

    fn block_gtype_inner(&mut self, ty: u32, row_major: bool) -> R<GType> {
        let t = self.t(ty)?;
        match t {
            SType::Matrix { .. } => {
                let GType::Matrix(m) = self.gtype(ty)? else { return fail("internal: matrix type") };
                Ok(GType::Matrix(MatrixType { row_major: m.row_major || row_major, ..m }))
            }
            SType::Array { elem, len } => Ok(GType::Array(Rc::new(self.block_gtype(elem, row_major)?), len)),
            SType::RuntimeArray { elem } => Ok(GType::Array(Rc::new(self.block_gtype(elem, row_major)?), -1)),
            SType::Struct { members } => {
                let fns = self.field_names(ty)?;
                let mut fields = Vec::new();
                for (i, m) in members.iter().enumerate() {
                    let rm = self.member_deco(ty, i, Decoration::RowMajor).is_some();
                    fields.push(crate::types::StructField { name: fns[i].clone(), ty: self.block_gtype(*m, rm)?, precision: None });
                }
                Ok(GType::Struct(Rc::new(crate::types::StructType { name: self.struct_name(ty), fields })))
            }
            _ => self.gtype(ty),
        }
    }

    fn explicit_size_of(&mut self, ty: u32, ms: Option<i64>, row_major: bool) -> R<i64> {
        self.enter()?;
        let r = self.explicit_size_inner(ty, ms, row_major);
        self.leave();
        r
    }

    fn explicit_size_inner(&mut self, ty: u32, ms: Option<i64>, row_major: bool) -> R<i64> {
        let t = self.t(ty)?;
        Ok(match t {
            SType::Int { width, .. } | SType::Float { width } => i64::from(width / 8),
            SType::Bool => 4,
            SType::Vector { comp, n } => n * self.explicit_size_of(comp, None, false)?,
            SType::Matrix { col, n } => {
                let SType::Vector { comp, n: cn } = self.t(col)? else { return Err(CompileError::internal("Cannot read properties of undefined (reading 'comp')")) };
                let cs = self.explicit_size_of(comp, None, false)?;
                let count = if row_major { cn } else { n };
                let vn = if row_major { n } else { cn };
                // JS arithmetic on numbers: cs / 4 is exact for the sizes 4 and 8
                let stride = ms.unwrap_or(if vn == 2 { 8 * (cs / 4) } else { 16 * (cs / 4) });
                (count - 1) * stride + vn * cs
            }
            SType::Array { elem, len } => {
                let stride = match self.deco0(ty, Decoration::ArrayStride) {
                    Some(s) => s as i64,
                    None => self.explicit_laid(elem, ms, row_major)?.size,
                };
                (len - 1).max(0) * stride + self.explicit_size_of(elem, ms, row_major)?
            }
            SType::RuntimeArray { .. } => 0,
            SType::Struct { .. } => self.explicit_end(ty)?,
            SType::Pointer { sc: SC::PhysicalStorageBuffer, .. } => 8,
            _ => 0,
        })
    }

    /// Bytes up to the end of the last member of an explicitly laid out struct (without trailing padding).
    pub(crate) fn explicit_end(&mut self, struct_id: u32) -> R<i64> {
        let SType::Struct { members } = self.t(struct_id)? else { return Err(CompileError::internal("Cannot read properties of undefined (reading 'members')")) };
        let mut end = 0i64;
        for (i, m) in members.iter().enumerate() {
            let off = self.member_deco0(struct_id, i, Decoration::Offset).unwrap_or(0) as i64;
            let ms = self.member_deco0(struct_id, i, Decoration::MatrixStride).map(|x| x as i64);
            let rm = self.member_deco(struct_id, i, Decoration::RowMajor).is_some();
            end = end.max(off + self.explicit_size_of(*m, ms, rm)?);
        }
        Ok(end)
    }

    pub(crate) fn declare_uniform_constant(&mut self, g: &Global) -> R<()> {
        if self.is_tensor_type(g.pointee) {
            return self.declare_tensor(g);
        }
        let binding = self.deco0(g.id, Decoration::Binding).map(|b| b as i64);
        let location = self.deco0(g.id, Decoration::Location).map(|b| b as i64);
        let raw_name = self.names.get(&g.id).cloned();
        if self.is_opaque_type(g.pointee) {
            let leaf_id = self.array_leaf_type(g.pointee)?;
            let leaf = self.t(leaf_id)?;
            // SPIR-V uniforms are matched between stages by location / binding, not by name.
            let kind = if matches!(leaf, SType::Image { mode: 2, .. }) { "image" } else { "sampler" };
            let gl_base = if let Some(l) = location {
                format!("spv_u{l}")
            } else if let Some(b) = binding {
                format!("spv_{kind}_b{b}")
            } else {
                match &raw_name {
                    Some(n) if !n.is_empty() => n.clone(),
                    _ => format!("spv_{kind}_{}", g.id),
                }
            };
            let sn = sanitize(raw_name.as_deref());
            let anon = if kind == "image" { "img" } else { "tex" };
            // Modules without debug names (Vulkan's usually are) need a name of their own for each descriptor.
            let wbase = if !sn.is_empty() {
                sn
            } else if self.env == SpirvEnv::Vulkan {
                format!("{anon}{}", g.id)
            } else {
                anon.to_string()
            };
            let p = self.opaque_handles(g.id, g.pointee, &gl_base, binding, &wbase)?;
            // (The Vulkan environment has no default uniform block: resources are descriptors.)
            if self.env != SpirvEnv::Vulkan {
                let ty = self.gtype(g.pointee)?;
                self.default_uniforms.push(Rc::new(RefCell::new(new_default_uniform(gl_base, ty, String::new(), location, binding))));
            }
            self.global_vals.insert(g.id, Val::Ptr(p));
            return Ok(());
        }
        // Loose uniform in the default uniform block (a struct or array may contain samplers).
        let valid_ident = |s: &str| {
            let mut c = s.chars();
            matches!(c.next(), Some(f) if f.is_ascii_alphabetic() || f == '_') && c.all(|x| x.is_ascii_alphanumeric() || x == '_')
        };
        let mut gl_name = if let Some(l) = location {
            format!("spv_u{l}")
        } else {
            match &raw_name {
                Some(n) if !n.is_empty() && valid_ident(n) => n.clone(),
                _ => format!("spv_uniform_{}", g.id),
            }
        };
        if self.default_uniforms.iter().any(|u| u.borrow().name == gl_name) {
            gl_name = format!("{gl_name}_{}", g.id);
        }
        let gt = self.gtype(g.pointee)?;
        let member = self.tr.names.borrow_mut().ident(&gl_name);
        let m = self.tr.layout.rep(&gt, Layout::Std140, true)?;
        let opaque = self.contains_opaque_type(g.pointee);
        if !opaque {
            self.wt(g.pointee)?;
        }
        let mut decl = new_default_uniform(gl_name.clone(), gt.clone(), member.clone(), location, None);
        if let Some(init) = g.init {
            if self.consts.contains_key(&init) || self.undefs.contains_key(&init) {
                // Initializer: the uniform's initial value (flattened scalars; the linker writes them with the block layout).
                fn flat(v: &CVal, out: &mut Vec<ConstScalar>) {
                    match v {
                        CVal::A(a) => a.iter().for_each(|x| flat(x, out)),
                        CVal::S(s) => out.push(s.clone()),
                    }
                }
                let mut vs = Vec::new();
                flat(&self.const_val(init)?, &mut vs);
                decl.init = Some(ConstVal { ty: gt.clone(), v: vs });
            }
        }
        self.default_uniforms.push(Rc::new(RefCell::new(decl)));
        self.uses_default_block = true;
        let mut data = Ptr::reference(format!("_u.{member}"), Rc::new(Rep::Mem(m)), g.pointee);
        data.readonly = true;
        if !opaque {
            self.global_vals.insert(g.id, Val::Ptr(data));
            return Ok(());
        }
        // Samplers inside structs / arrays: their own resources, named like the linker's uniform leaves.
        let mut unit = binding;
        let p = self.uniform_tree(g.id, raw_name.as_deref(), &mut unit, g.pointee, &gl_name, Some(data), "")?;
        self.global_vals.insert(g.id, Val::Ptr(p));
        Ok(())
    }

    fn uniform_tree(&mut self, gid: u32, raw_name: Option<&str>, unit: &mut Option<i64>, ty: u32, name: &str, d: Option<Ptr>, path: &str) -> R<Ptr> {
        let no_d = || CompileError::internal("Cannot read properties of null (reading 'kind')");
        if !self.contains_opaque_type(ty) {
            return d.ok_or_else(no_d);
        }
        let sn = sanitize(raw_name);
        let tex = if sn.is_empty() { "tex".to_string() } else { sn };
        if self.is_opaque_type(ty) {
            let n = self.opaque_count(ty)?;
            let p = self.opaque_handles(gid, ty, name, *unit, &format!("{tex}_{gid}{path}"))?;
            if let Some(u) = unit.as_mut() {
                *u += n;
            }
            return Ok(p);
        }
        let t = self.t(ty)?;
        match t {
            SType::Struct { members } => {
                let fns = self.field_names(ty)?;
                let mut ms = Vec::new();
                for (i, mt) in members.iter().enumerate() {
                    let sub = if self.is_opaque_type(*mt) {
                        None
                    } else {
                        let dd = d.clone().ok_or_else(no_d)?;
                        Some(self.step(&dd, &Idx { c: Some(i as i64), code: i.to_string(), wide: None })?)
                    };
                    ms.push(self.uniform_tree(gid, raw_name, unit, *mt, &format!("{name}.{}", fns[i]), sub, &format!("{path}_{}", fns[i]))?);
                }
                let mut p = Ptr::new(PKind::Members, "", rep_nat(), ty);
                p.members = Some(ms);
                Ok(p)
            }
            SType::Array { elem, len } => {
                let mut ms = Vec::new();
                for k in 0..len {
                    let sub = if self.is_opaque_type(elem) {
                        None
                    } else {
                        let dd = d.clone().ok_or_else(no_d)?;
                        Some(self.step(&dd, &Idx { c: Some(k), code: k.to_string(), wide: None })?)
                    };
                    ms.push(self.uniform_tree(gid, raw_name, unit, elem, &format!("{name}[{k}]"), sub, &format!("{path}_{k}"))?);
                }
                let mut p = Ptr::new(PKind::Members, "", rep_nat(), ty);
                p.members = Some(ms);
                Ok(p)
            }
            _ => fail("unsupported uniform type"),
        }
    }

    /// Innermost element type of a (nested) array type.
    pub(crate) fn array_leaf_type(&self, ty: u32) -> R<u32> {
        let mut ty = ty;
        let mut t = self.t(ty)?;
        loop {
            match t {
                SType::RuntimeArray { .. } => return fail("unsized sampler arrays are not supported"),
                SType::Array { elem, .. } => {
                    ty = elem;
                    t = self.t(ty)?;
                }
                _ => return Ok(ty),
            }
        }
    }

    /// Number of leaves of a (nested) array of opaque handles.
    pub(crate) fn opaque_count(&self, ty: u32) -> R<i64> {
        self.enter()?;
        let r = self.opaque_count_inner(ty);
        self.leave();
        r
    }

    fn opaque_count_inner(&self, ty: u32) -> R<i64> {
        Ok(match self.t(ty)? {
            SType::Array { elem, len } => len * self.opaque_count(elem)?,
            _ => 1,
        })
    }

    pub(crate) fn contains_opaque_type(&self, ty: u32) -> bool {
        if self.enter().is_err() {
            self.overflow.set(true);
            return false;
        }
        let r = self.contains_opaque_inner(ty);
        self.leave();
        r
    }

    fn contains_opaque_inner(&self, ty: u32) -> bool {
        match self.types.get(&ty) {
            None => false,
            Some(SType::Struct { members }) => members.iter().any(|m| self.contains_opaque_type(*m)),
            Some(SType::Array { elem, .. } | SType::RuntimeArray { elem }) => self.contains_opaque_type(*elem),
            Some(t) => matches!(t, SType::Image { .. } | SType::Sampler | SType::SampledImage { .. }),
        }
    }

    /// The handles of the descriptors of `var_id` when they are a bindless array (see `bindless`): one descriptor entry, which binds nothing.
    fn bindless_descriptors(&mut self, var_id: u32, ty: u32, leaf: &SType, leaf_id: u32, binding: Option<i64>, count: i64) -> R<Option<Ptr>> {
        if self.env != SpirvEnv::Vulkan {
            return Ok(None);
        }
        let set = self.deco0(var_id, Decoration::DescriptorSet).unwrap_or(0);
        let binding = binding.unwrap_or(0) as u32;
        let vk_count = count.clamp(1, u32::MAX as i64) as u32;
        let (gt, kind, texture, sampler, sampler_type, comparison) = match leaf {
            SType::SampledImage { image } if self.bindless_texture(count, set, binding) => {
                let mut sg = self.sampler_gtype(*image)?;
                sg.shadow = self.dref_images.contains(&var_id);
                // (A texel buffer has no sampler, whichever way the module spells it.)
                let buffer = sg.dim == crate::types::SamplerDim::Buffer;
                (GType::Sampler(sg), if buffer { DescriptorKind::SampledImage } else { DescriptorKind::CombinedImageSampler }, true, !buffer, Some(sg), false)
            }
            SType::Image { dim, mode, .. } if *mode != 2 && *dim != Dim::SubpassData && *dim != Dim::TileImageDataEXT && self.bindless_texture(count, set, binding) => {
                let mut sg = self.sampler_gtype(leaf_id)?;
                sg.shadow = self.dref_images.contains(&var_id);
                (GType::Sampler(sg), DescriptorKind::SampledImage, true, false, Some(sg), false)
            }
            // (A very long array of storage images: their texels are in the arena for each draw.)
            SType::Image { mode: 2, dim, .. } if *dim != Dim::SubpassData && *dim != Dim::TileImageDataEXT && (count >= crate::translator::stage_types::BINDLESS_ALWAYS_FROM || self.features.storage_table) => {
                let ig = self.image_gtype(leaf_id)?;
                let mut sg = self.sampler_gtype(leaf_id)?;
                sg.ms = ig.ms;
                let gt = GType::Image(ig);
                self.descriptors.push(DescriptorEntry { set, binding, element: 0, count: vk_count, kind: DescriptorKind::StorageImage, var: String::new(), sampler_var: None, sampler_type: Some(sg), comparison: false, input_attachment_index: None });
                self.uses_bindless = true;
                let mut p = Ptr::new(PKind::Handles, "", rep_nat(), ty);
                p.handles = Some(vec![Handle { tex: super::bindless::table_name(set, binding, 'I'), smp: String::new(), layer: Some(super::bindless::BINDLESS_LAYER) }]);
                p.handle_type = Some(gt);
                p.image = Some(Vec::new());
                return Ok(Some(p));
            }
            // (A sampler has a binding of its own unless every texture of the pipeline is read by hand.)
            SType::Sampler if self.features.pool_textures_from == 1 || count >= crate::translator::stage_types::BINDLESS_ALWAYS_FROM => {
                let gt = crate::types::SamplerType { dim: crate::types::SamplerDim::D2, arrayed: false, shadow: false, ms: false, s: crate::types::SampledKind::Float, bh: false };
                (GType::Sampler(gt), DescriptorKind::Sampler, false, true, None, self.dref_samplers.contains(&var_id))
            }
            _ => return Ok(None),
        };
        self.descriptors.push(DescriptorEntry {
            set,
            binding,
            element: 0,
            count: vk_count,
            kind,
            var: String::new(),
            sampler_var: None,
            sampler_type,
            comparison,
            input_attachment_index: None,
        });
        let handle = self.bindless_handle(set, binding, texture, sampler);
        let mut p = Ptr::new(PKind::Handles, "", rep_nat(), ty);
        p.handles = Some(vec![handle]);
        p.handle_type = Some(gt);
        p.image = Some(Vec::new());
        Ok(Some(p))
    }

    /// Sampler / image resources of a (nested array of) combined image sampler(s) or storage image(s): one
    /// resource per element, GL names `glBase[i][j]...`, bindings consecutive from `binding`.
    pub(crate) fn opaque_handles(&mut self, var_id: u32, ty: u32, gl_base: &str, binding: Option<i64>, wgsl_base: &str) -> R<Ptr> {
        let mut dims: Vec<i64> = Vec::new();
        let mut t = self.t(ty)?;
        while let SType::Array { elem, len } = t {
            dims.push(len);
            t = self.t(elem)?;
        }
        let leaf_id = self.array_leaf_type(ty)?;
        let leaf = self.t(leaf_id)?;
        let count: i64 = dims.iter().fold(1i64, |a, n| a.saturating_mul(*n));
        // The arrays no WebGPU binding holds: their lookups are made by hand (see `bindless`).
        if let Some(p) = self.bindless_descriptors(var_id, ty, &leaf, leaf_id, binding, count)? {
            return Ok(p);
        }
        // Hostile array sizes: the handles are created one by one (the GLSL front end caps the same expansion).
        if count > crate::translator::util::MAX_RESOURCE_ELEMENTS {
            return fail(format!("'{gl_base}': {count} elements exceed the supported maximum ({})", crate::translator::util::MAX_RESOURCE_ELEMENTS));
        }
        let mut names: Vec<String> = Vec::new();
        for i in 0..count {
            let mut r = i;
            let mut suffix = String::new();
            for d in (0..dims.len()).rev() {
                suffix = format!("[{}]{suffix}", r % dims[d]);
                r /= dims[d];
            }
            names.push(suffix);
        }
        let mut handles: Vec<Handle> = Vec::new();
        let mut images = Vec::new();
        let gt: GType;
        // Vulkan environment: descriptors are addressed by (set, binding, array element).
        let vk = self.env == SpirvEnv::Vulkan;
        let vk_set = self.deco0(var_id, Decoration::DescriptorSet).unwrap_or(0);
        let vk_binding = binding.unwrap_or(0) as u32;
        let vk_count = count.clamp(1, u32::MAX as i64) as u32;
        match &leaf {
            SType::SampledImage { image } => {
                let mut sg = self.sampler_gtype(*image)?;
                if vk {
                    // A depth texture is one something compares against (an image type's Depth operand is no indication).
                    sg.shadow = self.dref_images.contains(&var_id);
                }
                gt = GType::Sampler(sg);
                {
                    // (An integer texture has no sampler when the stages have more of them than WebGPU has.)
                    let sampler_less = vk && self.features.sampler_less_ints && sg.s != crate::types::SampledKind::Float && !sg.shadow;
                    for i in 0..count {
                        let base = format!("{wgsl_base}{}", if dims.is_empty() { String::new() } else { format!("_{i}") });
                        let res = SamplerResource {
                            gl_name: format!("{gl_base}{}", names[i as usize]),
                            ty: sg,
                            tex_var: format!("{base}_t"),
                            smp_var: if sampler_less { String::new() } else { format!("{base}_s") },
                            binding: binding.map(|b| b + i),
                        };
                        handles.push(Handle { tex: res.tex_var.clone(), smp: res.smp_var.clone(), layer: None });
                        if vk {
                            self.descriptors.push(DescriptorEntry {
                                set: vk_set,
                                binding: vk_binding,
                                element: i as u32,
                                count: vk_count,
                                kind: if sampler_less { DescriptorKind::SampledImage } else { DescriptorKind::CombinedImageSampler },
                                var: res.tex_var.clone(),
                                sampler_var: (!sampler_less).then(|| res.smp_var.clone()),
                                sampler_type: Some(sg),
                                comparison: sg.shadow,
                                input_attachment_index: None,
                            });
                        }
                        self.tr.samplers.push(res);
                    }
                }
            }
            // Vulkan environment (VK_EXT_shader_tile_image): the color attachment at the location of the variable, read at the
            // fragment's own position through a copy of it the draw takes. These are not descriptors.
            SType::Image { dim, .. } if vk && *dim == Dim::TileImageDataEXT => {
                let sg = self.sampler_gtype(leaf_id)?;
                gt = GType::Sampler(sg);
                let first = self.deco0(var_id, Decoration::Location).unwrap_or(0);
                for i in 0..count {
                    let target = crate::translator::TileTarget::Color(first + i as u32);
                    let var = crate::translator::tile_var(target);
                    handles.push(Handle { tex: var.clone(), smp: String::new(), layer: None });
                    if !self.tile_reads.iter().any(|t| t.target == target) {
                        self.tile_reads.push(crate::translator::TileRead { target, var, sampled: sg.s });
                    }
                }
            }
            // Vulkan environment: an input attachment (a texture read at the fragment's own position).
            SType::Image { dim, .. } if vk && *dim == Dim::SubpassData => {
                let mut sg = self.sampler_gtype(leaf_id)?;
                sg.shadow = self.dref_images.contains(&var_id);
                gt = GType::Sampler(sg);
                for i in 0..count {
                    let tex = format!("{wgsl_base}{}_t", if dims.is_empty() { String::new() } else { format!("_{i}") });
                    handles.push(Handle { tex: tex.clone(), smp: String::new(), layer: None });
                    // (Its fetch reads the view's swizzle from the state record, as the fetch of a sampled image does.)
                    self.tr.samplers.push(SamplerResource { gl_name: format!("{gl_base}{}", names[i as usize]), ty: sg, tex_var: tex.clone(), smp_var: String::new(), binding: None });
                    self.descriptors.push(DescriptorEntry {
                        set: vk_set,
                        binding: vk_binding,
                        element: i as u32,
                        count: vk_count,
                        kind: DescriptorKind::InputAttachment,
                        var: tex,
                        sampler_var: None,
                        sampler_type: Some(sg),
                        comparison: false,
                        input_attachment_index: self.deco0(var_id, Decoration::InputAttachmentIndex),
                    });
                }
            }
            // Vulkan environment: a sampled image on its own; OpSampledImage pairs it with a sampler.
            SType::Image { mode, .. } if vk && *mode != 2 => {
                let mut sg = self.sampler_gtype(leaf_id)?;
                sg.shadow = self.dref_images.contains(&var_id);
                gt = GType::Sampler(sg);
                {
                    for i in 0..count {
                        let tex = format!("{wgsl_base}{}_t", if dims.is_empty() { String::new() } else { format!("_{i}") });
                        handles.push(Handle { tex: tex.clone(), smp: String::new(), layer: None });
                        // The emulated sampler state (unnormalized coordinates, border colors, the view's swizzle) is
                        // looked up by the texture variable, as with a combined image sampler.
                        self.tr.samplers.push(SamplerResource { gl_name: format!("{gl_base}{}", names[i as usize]), ty: sg, tex_var: tex.clone(), smp_var: String::new(), binding: None });
                        self.descriptors.push(DescriptorEntry {
                            set: vk_set,
                            binding: vk_binding,
                            element: i as u32,
                            count: vk_count,
                            kind: DescriptorKind::SampledImage,
                            var: tex,
                            sampler_var: None,
                            sampler_type: Some(sg),
                            comparison: false,
                            input_attachment_index: None,
                        });
                    }
                }
            }
            // Vulkan environment: a sampler on its own (its type is that of the image it is paired with).
            SType::Sampler if vk => {
                gt = GType::Sampler(crate::types::SamplerType {
                    dim: crate::types::SamplerDim::D2,
                    arrayed: false,
                    shadow: false,
                    ms: false,
                    s: crate::types::SampledKind::Float,
                    bh: false,
                });
                for i in 0..count {
                    let smp = format!("{wgsl_base}{}_s", if dims.is_empty() { String::new() } else { format!("_{i}") });
                    handles.push(Handle { tex: String::new(), smp: smp.clone(), layer: None });
                    self.descriptors.push(DescriptorEntry {
                        set: vk_set,
                        binding: vk_binding,
                        element: i as u32,
                        count: vk_count,
                        kind: DescriptorKind::Sampler,
                        var: smp,
                        sampler_var: None,
                        sampler_type: None,
                        comparison: self.dref_samplers.contains(&var_id),
                        input_attachment_index: None,
                    });
                }
            }
            SType::Image { mode: 2, format, ms, .. } => {
                let ig = self.image_gtype(leaf_id)?;
                gt = GType::Image(ig);
                let fmt_name = image_format_name(*format);
                let reads = self.image_reads.contains(&var_id);
                let writes = self.image_writes.contains(&var_id);
                let atomics = self.image_atomics.contains(&var_id);
                let mut access = if reads && writes { ImageAccessKind::ReadWrite } else if reads { ImageAccessKind::Read } else { ImageAccessKind::Write };
                if self.deco(var_id, Decoration::NonWritable).is_some() {
                    access = ImageAccessKind::Read;
                }
                if self.deco(var_id, Decoration::NonReadable).is_some() {
                    access = ImageAccessKind::Write;
                }
                if atomics {
                    access = ImageAccessKind::ReadWrite;
                }
                // Format-less images (Unknown format): StorageImageWriteWithoutFormat / StorageImageReadWithoutFormat
                // (GL_EXT_shader_image_load_formatted) use the image unit's format, as in GLSL (Translator.declareOpaque).
                // (A 64-bit integer image (`R64ui`, `R64i`) is held as the two 32-bit words of its texels, the low one first: the 32-bit
                // two channel format of the texture, which the 64-bit reads, writes and atomics (see `wide_image`) convert.)
                let format_s: String = match fmt_name {
                    Some("r64ui") => "rg32uint".to_string(),
                    Some("r64i") => "rg32sint".to_string(),
                    Some(n) => match image_format(n) {
                        Some(f) => f.to_string(),
                        None => return fail(format!("image format {n} is not supported")),
                    },
                    None => "rgba8unorm".to_string(),
                };
                // (`SPV_NV_shader_atomic_fp16_vector`: the atomics of the halves of an `rg16f` or `rgba16f` image.)
                let half_vectors = self.caps.contains(&super::calls_atomics::CAP_ATOMIC_FLOAT16_VECTOR) && ["rg16float", "rgba16float"].contains(&format_s.as_str());
                if atomics && !half_vectors && !matches!(fmt_name, Some("r64ui" | "r64i")) && !["r32uint", "r32sint", "r32float"].contains(&format_s.as_str()) {
                    return fail("image atomics require an r32ui, r32i, r32f, r64ui, r64i, rg16f or rgba16f image");
                }
                // Multisample images only queried for their size / sample count need no binding (image state record).
                let size_only = *ms && !reads && !writes && !atomics;
                // Formats / accesses storage textures lack (see image-codec.ts): buffer-backed, as GLSL images.
                let coherent = self.deco(var_id, Decoration::Coherent).is_some() || self.deco(var_id, Decoration::Volatile).is_some();
                let tier1 = self.features.storage_tier1;
                let ia = match access {
                    ImageAccessKind::Read => ImageAccess::Read,
                    ImageAccessKind::Write => ImageAccess::Write,
                    ImageAccessKind::ReadWrite => ImageAccess::ReadWrite,
                };
                let has_fmt = fmt_name.is_some();
                let buffered = !size_only
                    && if vk {
                        // The texels of an image used with atomics, or in a format or with an access WebGPU's storage textures
                        // lack, are copied into a storage buffer around the draw / dispatch and coded as GL's buffer-backed images.
                        // An image without a format takes the format of the view bound to it, which only the descriptor knows:
                        // its texels are copied the same way and decoded by the format code of the descriptor's state record.
                        atomics
                            || !has_fmt
                            || !native_image_access(&format_s, ia, StorageCaps { tier1, tier2: self.features.storage_tier2 })
                            // (`A2B10G10R10_UINT` is held in a 16-bit integer texture, whose clears reach 10-bit channels.)
                            || format_s == "rgb10a2uint"
                            // (An image the pipeline binds as a buffer: it has more storage images than WebGPU has storage textures.)
                            || self.features.buffered_images.contains(vk_set, vk_binding)
                            // (An image the shader orders its accesses to, or declares coherent, and both reads and writes: its accesses are
                            // 32-bit atomics, which the invocations of the draw or dispatch see in order.)
                            || ((coherent || self.image_ordered.contains(&var_id)) && access == ImageAccessKind::ReadWrite)
                    } else {
                        atomics
                            || (has_fmt
                                && ((coherent && access == ImageAccessKind::ReadWrite)
                                    || !native_image_access(&format_s, ia, StorageCaps { tier1, tier2: self.features.storage_tier2 })))
                            // Format-less stores without texture-formats-tier1 and format-less loads: buffer-backed, coded with the unit's format.
                            || (!has_fmt && writes && !tier1)
                            || (!has_fmt && reads)
                    };
                for i in 0..count {
                    let res = Rc::new(RefCell::new(ImageResource {
                        gl_name: format!("{gl_base}{}", names[i as usize]),
                        ty: ig,
                        wgsl_var: format!("{wgsl_base}{}", if dims.is_empty() { String::new() } else { format!("_{i}") }),
                        format: format_s.clone(),
                        access: if size_only { ImageAccessKind::Read } else { access },
                        binding: binding.map(|b| b + i),
                        buffered,
                        size_only,
                        formatless: !has_fmt,
                    }));
                    handles.push(Handle { tex: res.borrow().wgsl_var.clone(), smp: String::new(), layer: None });
                    if vk {
                        self.descriptors.push(DescriptorEntry {
                            set: vk_set,
                            binding: vk_binding,
                            element: i as u32,
                            count: vk_count,
                            kind: DescriptorKind::StorageImage,
                            var: res.borrow().wgsl_var.clone(),
                            sampler_var: None,
                            sampler_type: None,
                            comparison: false,
                            input_attachment_index: None,
                        });
                    }
                    self.tr.images.push(res.clone());
                    images.push(res);
                }
            }
            _ => return fail("separate images and samplers are not supported in OpenGL SPIR-V (use combined image samplers)"),
        }
        let mut p = Ptr::new(PKind::Handles, "", rep_nat(), ty);
        p.handles = Some(handles);
        p.handle_type = Some(gt);
        p.image = Some(images);
        Ok(p)
    }
}

fn new_default_uniform(name: String, ty: GType, member: String, location: Option<i64>, binding: Option<i64>) -> DefaultUniformDecl {
    DefaultUniformDecl {
        name,
        ty,
        member,
        location,
        binding,
        builtin: false,
        hidden: false,
        precision: None,
        storage_type: None,
        use_: None,
        init: None,
    }
}
