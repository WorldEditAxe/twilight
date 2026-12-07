//! Variable pointers into storage buffers (SPV_KHR_variable_pointers). The pointer a module selects (OpSelect, OpPhi),
//! passes to a function or returns from one is a runtime value: one `u32` holding the buffer's slot in the top bits and
//! the byte offset in the rest. The storage buffers of such a module are raw word arrays (`raw.rs`); a pointer of this
//! kind is a [`RawPtr`] whose variable is `vpd`, a family of accessors (`vpd_ld`, `vpd_st`, `vpd_and`, `vpd_or`, and the
//! atomics) that pick the buffer from the top bits of the word index and are declared at the end of the module.
use crate::spirv::spirv::{Decoration, Instruction, Op, StorageClass as SC};
use crate::translator::stage_types::SpirvEnv;

use super::base::SpirvFrontend;
use super::ir::*;
use super::memory::Idx;

/// The variable name of the dispatching accessors.
pub(crate) const VPD: &str = "vpd";
/// The variable name of the accessors of the device address space (SPV_KHR_physical_storage_buffer). A pointer into it
/// is one `u32`: the byte offset in the arena the embedder binds, where address 0 is the null pointer. The 64-bit
/// address the shader sees is that offset in the low word and [`BDA_ADDRESS_HIGH`] in the high one.
pub(crate) const BDA: &str = "bda";
/// The high word of every device address.
pub(crate) const BDA_ADDRESS_HIGH: u32 = 1;
/// The encoding of OpConstantNull: a slot no buffer has.
const NULL_PTR: &str = "0xffffffffu";
pub(crate) const CAP_VARIABLE_POINTERS_STORAGE_BUFFER: u32 = 4441;
pub(crate) const CAP_VARIABLE_POINTERS: u32 = 4442;
/// `WorkgroupMemoryExplicitLayoutKHR`: Workgroup variables of Block types with offsets that may overlap.
pub(crate) const CAP_WORKGROUP_EXPLICIT_LAYOUT: u32 = 4428;

impl SpirvFrontend {
    /// Decides whether the module uses variable pointers and, if so, how many bits name the buffer.
    pub(crate) fn vp_setup(&mut self, used: &[Global], reach: &[std::rc::Rc<SpvFn>]) -> R<()> {
        // (An untyped pointer is selected, passed on and compared like any other, so its module is one of variable pointers.)
        let untyped = self.untyped_mode();
        self.vp_mode = self.env == SpirvEnv::Vulkan && (untyped || self.caps.contains(&CAP_VARIABLE_POINTERS) || self.caps.contains(&CAP_VARIABLE_POINTERS_STORAGE_BUFFER));
        if !self.vp_mode {
            return Ok(());
        }
        // Workgroup memory: with the full capability, a pointer to a Workgroup variable that is selected, passed on or
        // advanced at run time makes every Workgroup variable a raw array too. A Workgroup variable that is untyped does the
        // same: what it holds is only known where it is accessed.
        if untyped || self.caps.contains(&CAP_VARIABLE_POINTERS) {
            let wg_ptr = |s: &Self, ty: u32| matches!(s.types.get(&ty), Some(SType::Pointer { sc: SC::Workgroup, .. }));
            // A variable that holds such a pointer.
            let holds_wg_ptr = |s: &Self, ty: u32| matches!(s.types.get(&ty), Some(SType::Pointer { pointee, .. }) if wg_ptr(s, *pointee));
            self.wg_mode = used.iter().any(|g| untyped && g.sc == SC::Workgroup && self.is_untyped_ptr_type(g.ty))
                || used.iter().any(|g| holds_wg_ptr(self, g.ty))
                || reach.iter().any(|f| {
                    f.params.iter().any(|(_, t)| wg_ptr(self, *t))
                        || f.vars.iter().any(|v| holds_wg_ptr(self, v.w[0]))
                        || f.blocks.iter().any(|b| {
                            b.phis.iter().chain(b.body.iter()).any(|i| match i.op {
                                Op::Select
                                | Op::Phi
                                | Op::Load
                                | Op::FunctionCall
                                | Op::PtrAccessChain
                                | Op::InBoundsPtrAccessChain
                                | Op::UntypedPtrAccessChainKHR
                                | Op::UntypedInBoundsPtrAccessChainKHR => wg_ptr(self, i.w[0]),
                                Op::PtrEqual | Op::PtrNotEqual | Op::PtrDiff => self.result_types.get(&i.w[2]).is_some_and(|t| wg_ptr(self, *t)),
                                _ => false,
                            })
                        })
                });
        }
        let mut n = 0i64;
        for g in used {
            if g.sc == SC::Workgroup && self.wg_mode {
                n += 1;
                continue;
            }
            if g.sc != SC::StorageBuffer {
                continue;
            }
            let mut t = g.pointee;
            let mut count = 1i64;
            while let SType::Array { elem, len } = self.t(t)? {
                count = count.saturating_mul(len.max(1));
                t = elem;
            }
            n = n.saturating_add(count);
        }
        // A slot for the device address space, the memory of the buffers the heaps' descriptors hold.
        self.vp_arena = used.iter().any(|g| self.heap_variable(g.id).is_some());
        if self.vp_arena {
            n += 1;
        }
        // The slots 0..n are the buffers; the all-ones slot is the null pointer.
        let mut bits = 1u32;
        while (1i64 << bits) < n + 1 {
            bits += 1;
        }
        if bits > 12 {
            return fail("too many storage buffers for variable pointers");
        }
        self.vp_bits = bits;
        Ok(())
    }

    /// Whether the values of the pointer type `ty` are `u32` encodings held in WGSL variables.
    pub(crate) fn is_dyn_ptr_type(&self, ty: u32) -> bool {
        if self.is_psb_type(ty) {
            return true;
        }
        self.vp_mode
            && match self.types.get(&ty) {
                Some(SType::Pointer { sc: SC::StorageBuffer, pointee }) => !self.is_opaque_type(*pointee),
                Some(SType::Pointer { sc: SC::Workgroup, .. }) => self.wg_mode,
                _ => false,
            }
    }

    /// Whether `ty` is a pointer into the device address space.
    pub(crate) fn is_psb_type(&self, ty: u32) -> bool {
        self.env == SpirvEnv::Vulkan && matches!(self.types.get(&ty), Some(SType::Pointer { sc: SC::PhysicalStorageBuffer, .. }))
    }

    /// OpConvertUToPtr, OpConvertPtrToU and OpBitcast between a pointer into the device address space and a 64-bit
    /// integer, a vector of two 32-bit integers or another such pointer. `false`: not one of those.
    pub(crate) fn psb_convert(&mut self, ins: &Instruction) -> R<bool> {
        let w = &ins.w;
        if !matches!(ins.op, Op::ConvertUToPtr | Op::ConvertPtrToU | Op::Bitcast) || w.len() < 3 {
            return Ok(false);
        }
        let (rt, id) = (w[0], w[1]);
        let src = self.type_of(w[2])?;
        let (from_ptr, to_ptr) = (self.is_psb_type(src), self.is_psb_type(rt));
        if !from_ptr && !to_ptr {
            return Ok(false);
        }
        // The address as the two words of a `vec2<u32>`; the arena offset is the low one.
        let words = |this: &mut Self, ty: u32, code: &str| -> R<String> {
            let wt = this.wt(ty)?;
            Ok(if wt == "vec2<u32>" { code.to_string() } else { format!("bitcast<vec2<u32>>({code})") })
        };
        match (from_ptr, to_ptr) {
            (true, true) => {
                let e = self.vp_operand(w[2])?;
                self.vp_define(id, rt, &e)?;
            }
            (false, true) => {
                let a = self.operand_code(w[2])?;
                let a = words(self, src, &a)?;
                self.vp_define(id, rt, &format!("({a}).x"))?;
            }
            _ => {
                let e = self.vp_operand(w[2])?;
                let a = format!("vec2<u32>({e}, {}u)", BDA_ADDRESS_HIGH);
                let to = self.wt(rt)?;
                self.def(id, rt, &if to == "vec2<u32>" { a } else { format!("bitcast<{to}>({a})") })?;
            }
        }
        Ok(true)
    }

    /// Whether the instruction defines a value of that kind (rather than a textual reference).
    pub(crate) fn is_vp_value_inst(&self, i: &Instruction) -> bool {
        matches!(i.op, Op::Select | Op::Phi | Op::FunctionCall | Op::Load) && self.is_dyn_ptr_type(i.w[0])
    }

    /// The pointer of the pointer type `ty` held in the WGSL value `code`.
    pub(crate) fn vp_ptr(&mut self, code: &str, ty: u32) -> R<Ptr> {
        let SType::Pointer { pointee, .. } = self.t(ty)? else { return fail("internal: not a pointer type") };
        let var = if self.is_psb_type(ty) {
            self.bda_used = true;
            BDA
        } else {
            self.vp_used = true;
            VPD
        };
        let mut p = Ptr::new(PKind::Raw, "", rep_nat(), pointee);
        p.raw = Some(Box::new(RawPtr { var: var.to_string(), off: code.to_string(), off_c: None, wide: None, ms: None, rm: false, cstride: None, extent: None, guard: None }));
        Ok(p)
    }

    /// The `u32` encoding of the pointer `p`.
    pub(crate) fn vp_enc(&self, p: &Ptr) -> R<String> {
        // (An element of an array of blocks, the index known at run time: the encoding of the element that it picks.)
        if let Some(sel) = p.sel.as_deref().filter(|_| p.kind == PKind::Sel) {
            let opts = sel.opts.iter().map(|o| self.vp_enc(o)).collect::<R<Vec<_>>>()?;
            return Ok(format!("array<u32, {}>({})[{}]", opts.len(), opts.join(", "), sel.idx));
        }
        let Some(rp) = p.raw.as_deref().filter(|_| p.kind == PKind::Raw) else { return fail("a variable pointer must point into a storage buffer") };
        // (A location with a 64-bit offset does not fit the one word a pointer selected at run time is: the device addresses are the
        // exception, they are 32-bit offsets of the arena.)
        if rp.var != BDA && (rp.wide.is_some() || rp.off_c.is_some_and(|c| !(0..=i64::from(u32::MAX)).contains(&c))) {
            return fail("a pointer past 4 GiB of a block cannot be selected or passed on at run time");
        }
        // (A buffer of a heap is a pointer of the storage buffer class here: its slot is the one after the buffers'.)
        if rp.var == BDA && rp.extent.is_some() && self.vp_arena {
            return Ok(format!("({}u + {})", (self.vp_roots.len() as u64) << (32 - self.vp_bits), rp.off));
        }
        if rp.var == VPD || rp.var == BDA {
            return Ok(rp.off.clone());
        }
        let Some(slot) = self.vp_roots.iter().position(|v| *v == rp.var) else { return fail("a variable pointer must point into a storage buffer") };
        let base = (slot as u64) << (32 - self.vp_bits);
        Ok(match rp.off_c {
            Some(c) => format!("{}u", base + c.max(0) as u64),
            None => format!("({base}u + {})", rp.off),
        })
    }

    /// The encoding of the pointer value `id` (a null constant is the null pointer).
    pub(crate) fn vp_operand(&mut self, id: u32) -> R<String> {
        if let Some(Val::Ptr(p)) = self.values.get(&id) {
            let p = p.clone();
            return self.vp_enc(&p);
        }
        if let Some(ty) = self.consts.get(&id).map(|c| c.ty).or_else(|| self.undefs.get(&id).copied()) {
            // (The null pointer of the device address space is address 0, the arena's reserved first bytes.)
            return Ok(if self.is_psb_type(ty) { "0u" } else { NULL_PTR }.to_string());
        }
        fail(format!("id {id} is not a pointer"))
    }

    /// Defines the pointer value `id` of the pointer type `ty` as the encoding `code`.
    pub(crate) fn vp_define(&mut self, id: u32, ty: u32, code: &str) -> R<()> {
        self.def(id, ty, code)?;
        let p = self.vp_ptr(&format!("v{id}"), ty)?;
        self.values.insert(id, Val::Ptr(p));
        Ok(())
    }

    /// Every buffer a pointer can reach is written (or the pointer-dependent store could not be declared).
    pub(crate) fn vp_mark_written(&mut self) {
        self.vp_stores = true;
        for b in self.vp_blocks.iter().flatten() {
            let mut b = b.borrow_mut();
            if !b.readonly {
                b.written = true;
            }
        }
    }

    /// OpPtrAccessChain: the first index steps over whole pointees, the others as in OpAccessChain.
    pub(crate) fn vp_ptr_access_chain(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let id = w[1];
        let mut p = self.ptr_of(w[2])?;
        let Some(rp) = p.raw.as_deref().cloned().filter(|_| p.kind == PKind::Raw) else { return fail("OpPtrAccessChain needs a pointer into a storage buffer") };
        let Some(&elem) = w.get(3) else { return fail("OpPtrAccessChain without an element index") };
        let stride = match self.result_types.get(&w[2]).and_then(|t| self.pointer_stride(*t)) {
            Some(s) => i64::from(s),
            None => self.vp_pointee_size(p.ty)?,
        };
        let idx = self.index_idx(elem)?;
        p.raw = Some(Box::new(rp.plus_idx(&idx, stride)));
        for ix in w.sub(4) {
            let idx = self.index_idx(*ix)?;
            p = self.step(&p, &idx)?;
        }
        self.values.insert(id, Val::Ptr(p));
        Ok(())
    }

    /// The ArrayStride of the pointer type `ty`. Workgroup memory has no layout of its own for the stride to be of, so the decoration
    /// on a pointer into it is ignored (the elements are as far apart as their size).
    fn pointer_stride(&self, ty: u32) -> Option<u32> {
        if matches!(self.types.get(&ty), Some(SType::Pointer { sc: SC::Workgroup, .. })) {
            return None;
        }
        self.deco0(ty, Decoration::ArrayStride)
    }

    /// An index operand: its constant value, and its WGSL code.
    pub(crate) fn index_code(&mut self, ix: u32) -> R<(Option<i64>, String)> {
        let cv = match self.consts.get(&ix).map(|c| &c.v) {
            Some(CVal::S(crate::consteval::ConstScalar::Num(n))) => Some(*n),
            Some(CVal::S(crate::consteval::ConstScalar::Big(n))) => Some(*n as f64),
            _ => None,
        };
        let code = match cv {
            Some(n) => crate::jsnum::fmt(n),
            None => self.index_operand(ix)?,
        };
        Ok((cv.map(|n| n as i64), code))
    }

    /// The index operand `ix` for an access chain step: its constant value, its code, and, in a module translated with
    /// `TranslateFeatures::wide_indexing`, the words of its 64-bit value (a 32-bit index is extended by its signedness, as
    /// `SPV_EXT_shader_64bit_indexing` converts it), which the steps through raw blocks multiply by the stride in 64 bits.
    pub(crate) fn index_idx(&mut self, ix: u32) -> R<Idx> {
        let (c, code) = self.index_code(ix)?;
        if !self.features.wide_indexing || c.is_some() {
            return Ok(Idx { c, code, wide: None });
        }
        let operand = self.operand_code(ix)?;
        let ty = self.type_of(ix)?;
        let wide = if self.is_int64(ty) {
            let v = self.tr.fresh("ix");
            self.emit(&format!("let {v} = {operand};"));
            (format!("{v}.x"), format!("{v}.y"))
        } else {
            let signed = matches!(self.types.get(&ty), Some(SType::Int { signed: true, .. }));
            let lo = self.tr.fresh("ix");
            self.emit(&format!("let {lo} = u32({operand});"));
            if signed {
                let hi = self.tr.fresh("ix");
                self.emit(&format!("let {hi} = select(0u, 0xffffffffu, bitcast<i32>({lo}) < 0i);"));
                (lo, hi)
            } else {
                (lo, "0u".to_string())
            }
        };
        Ok(Idx { c, code, wide: Some(wide) })
    }

    /// The code of the index operand `ix`. A 64-bit one (SPV_EXT_shader_64bit_indexing) is cut down to 32 bits, saturating
    /// (only the steps of a module with `wide_indexing` keep the whole value: see [`SpirvFrontend::index_idx`]).
    pub(crate) fn index_operand(&mut self, ix: u32) -> R<String> {
        let code = self.operand_code(ix)?;
        if !self.is_int64(self.type_of(ix)?) {
            return Ok(code);
        }
        let v = self.tr.fresh("ix");
        self.emit(&format!("let {v} = {code};"));
        Ok(format!("select(0xffffffffu, {v}.x, {v}.y == 0u)"))
    }

    /// The size in bytes of a value of `ty` in a raw block.
    pub(crate) fn vp_pointee_size(&mut self, ty: u32) -> R<i64> {
        Ok(self.wg_layout(ty)?.0)
    }

    /// Size and alignment of `ty` in memory with an explicit layout, giving the types that have none (those of Workgroup
    /// variables) the natural one: members aligned to their size (at most a word), packed. The raw accessors read the
    /// offsets and strides from the decorations.
    pub(crate) fn wg_layout(&mut self, ty: u32) -> R<(i64, i64)> {
        self.enter()?;
        let r = self.wg_layout_inner(ty);
        self.leave();
        r
    }

    fn wg_layout_inner(&mut self, ty: u32) -> R<(i64, i64)> {
        Ok(match self.t(ty)? {
            SType::Int { width, .. } | SType::Float { width } => {
                let b = i64::from(width / 8);
                (b, b.min(4))
            }
            // (A word, 0 or 1: see `scalar_info`.)
            SType::Bool => (4, 4),
            SType::Vector { comp, n } => {
                let (s, a) = self.wg_layout(comp)?;
                (s * n, a)
            }
            SType::Matrix { col, n } => {
                let SType::Vector { comp, n: rows } = self.t(col)? else { return fail("internal: matrix of non-vectors") };
                let (cs, a) = self.wg_layout(comp)?;
                (super::raw::natural_matrix_stride(rows, cs) * n, a)
            }
            SType::Array { elem, len } => {
                let (s, a) = self.wg_layout(elem)?;
                let stride = match self.deco0(ty, Decoration::ArrayStride) {
                    Some(x) => i64::from(x),
                    None => {
                        let st = (s + a - 1) / a * a;
                        self.decos.entry(ty).or_default().insert(Decoration::ArrayStride, vec![st as u32]);
                        st
                    }
                };
                (stride * len, a)
            }
            SType::Struct { members } => {
                let (mut off, mut align) = (0i64, 1i64);
                for (i, m) in members.iter().enumerate() {
                    let (s, a) = self.wg_layout(*m)?;
                    let at = match self.member_deco0(ty, i, Decoration::Offset) {
                        Some(o) => i64::from(o),
                        None => {
                            let o = (off + a - 1) / a * a;
                            self.member_decos.entry(ty).or_default().entry(i as u32).or_default().insert(Decoration::Offset, vec![o as u32]);
                            o
                        }
                    };
                    off = at + s;
                    align = align.max(a);
                }
                ((off + align - 1) / align * align, align)
            }
            SType::Pointer { sc: SC::PhysicalStorageBuffer, .. } => (8, 8),
            other => return fail(format!("this type cannot be stored in memory reached through a variable pointer ({other:?})")),
        })
    }

    /// Whether the Workgroup variable `g` has an explicit layout: a Block, which may alias the other such variables. (In a
    /// module of untyped pointers only a variable decorated Aliased shares its memory, the others have a place of their own.)
    pub(crate) fn is_explicit_workgroup(&self, g: &Global) -> bool {
        self.env == SpirvEnv::Vulkan
            && self.caps.contains(&CAP_WORKGROUP_EXPLICIT_LAYOUT)
            && matches!(self.types.get(&g.pointee), Some(SType::Struct { .. }))
            && self.deco(g.pointee, Decoration::Block).is_some()
            && (!self.untyped_mode() || self.deco(g.id, Decoration::Aliased).is_some())
    }

    /// Sizes the array that the variables of explicit layout share: the largest of them.
    pub(crate) fn plan_workgroup_shared(&mut self, used: &[Global]) -> R<()> {
        // (How much memory the workgroup takes, whichever way it is held.)
        for g in used.iter().filter(|g| g.sc == SC::Workgroup) {
            if !self.is_explicit_workgroup(g) {
                self.workgroup_bytes += (self.wg_layout(g.pointee)?.0 + 3) / 4 * 4;
            }
        }
        for g in used.iter().filter(|g| g.sc == SC::Workgroup) {
            if self.is_explicit_workgroup(g) {
                let bytes = self.wg_layout(g.pointee)?.0;
                self.wg_shared_words = self.wg_shared_words.max((bytes + 3) / 4);
            }
        }
        Ok(())
    }

    /// Whether the workgroup memory is in the buffer of `TranslateFeatures::shared_in_buffer`.
    pub(crate) fn wg_in_buffer(&self) -> bool {
        self.features.shared_in_buffer
    }

    /// A pointer to `words` words of the part of the workgroup in the buffer (`reuse`: the words that were given out already), and where they are.
    pub(crate) fn wg_buffer_ptr(&mut self, pointee: u32, words: i64, reuse: Option<i64>) -> (Ptr, i64) {
        if self.wg_buffer_bytes == 0 && reuse.is_none() {
            self.wg_raw_names.push("_wg_mem".to_string());
            self.global_decls.push("var<private> _wg_b: u32;".to_string());
            self.global_decls.push("fn _wg_mem_ld(i: u32) -> u32 { return atomicLoad(&_wg_mem[i]); }".to_string());
            self.global_decls.push("fn _wg_mem_st(i: u32, x: u32) { atomicStore(&_wg_mem[i], x); }".to_string());
            self.global_decls.push("fn _wg_mem_and(i: u32, x: u32) { atomicAnd(&_wg_mem[i], x); }".to_string());
            self.global_decls.push("fn _wg_mem_or(i: u32, x: u32) { atomicOr(&_wg_mem[i], x); }".to_string());
        }
        let at = reuse.unwrap_or_else(|| {
            let at = self.wg_buffer_bytes;
            self.wg_buffer_bytes += words * 4;
            at
        });
        let mut raw = RawPtr::root("_wg_mem");
        raw.off = format!("(_wg_b + {at}u)");
        raw.off_c = None;
        let mut p = Ptr::new(PKind::Raw, "", rep_nat(), pointee);
        p.raw = Some(Box::new(raw));
        (p, at)
    }

    /// A Workgroup variable in the buffer of `TranslateFeatures::shared_in_buffer`.
    pub(crate) fn declare_workgroup_in_buffer(&mut self, g: &Global) -> R<()> {
        let (p, at) = if self.is_explicit_workgroup(g) {
            let words = self.wg_shared_words.max(1);
            let reuse = self.wg_buffer_view;
            self.wg_buffer_ptr(g.pointee, words, reuse)
        } else {
            let words = ((self.wg_layout(g.pointee)?.0 + 3) / 4).max(1);
            self.wg_buffer_ptr(g.pointee, words, None)
        };
        if self.is_explicit_workgroup(g) {
            self.wg_buffer_view = Some(at);
        }
        self.global_vals.insert(g.id, Val::Ptr(p));
        Ok(())
    }

    /// A Workgroup variable of explicit layout: the start of the array that all of them share, reached through the same
    /// accessors as any raw word array, so what one variable stores another one that overlaps it reads.
    pub(crate) fn declare_workgroup_view(&mut self, g: &Global) -> R<()> {
        let name = match &self.wg_shared {
            Some(n) => n.clone(),
            None => {
                let name = "wg_shared".to_string();
                self.wg_raw_names.push(name.clone());
                let words = self.wg_shared_words.max(1);
                let last = words - 1;
                self.global_decls.push(format!("var<workgroup> {name}: array<atomic<u32>, {words}>;"));
                self.global_decls.push(format!("fn {name}_ld(i: u32) -> u32 {{ return atomicLoad(&{name}[min(i, {last}u)]); }}"));
                self.global_decls.push(format!("fn {name}_st(i: u32, x: u32) {{ atomicStore(&{name}[min(i, {last}u)], x); }}"));
                self.global_decls.push(format!("fn {name}_and(i: u32, x: u32) {{ atomicAnd(&{name}[min(i, {last}u)], x); }}"));
                self.global_decls.push(format!("fn {name}_or(i: u32, x: u32) {{ atomicOr(&{name}[min(i, {last}u)], x); }}"));
                self.wg_shared = Some(name.clone());
                if self.wg_mode {
                    // Pointers selected at run time name the array like any other root.
                    self.vp_roots.push(name.clone());
                    self.vp_blocks.push(None);
                }
                name
            }
        };
        let mut p = Ptr::new(PKind::Raw, "", rep_nat(), g.pointee);
        p.raw = Some(Box::new(RawPtr::root(&name)));
        self.global_vals.insert(g.id, Val::Ptr(p));
        Ok(())
    }

    /// A Workgroup variable as a raw array of atomic words (reached through the accessors declared here, like the
    /// storage blocks the embedder declares).
    pub(crate) fn declare_workgroup_raw(&mut self, g: &Global) -> R<()> {
        let name = self.var_name(g.id, "v");
        self.wg_raw_names.push(name.clone());
        let words = ((self.wg_layout(g.pointee)?.0 + 3) / 4).max(1);
        let last = words - 1;
        self.global_decls.push(format!("var<workgroup> {name}: array<atomic<u32>, {words}>;"));
        self.global_decls.push(format!("fn {name}_ld(i: u32) -> u32 {{ return atomicLoad(&{name}[min(i, {last}u)]); }}"));
        self.global_decls.push(format!("fn {name}_st(i: u32, x: u32) {{ atomicStore(&{name}[min(i, {last}u)], x); }}"));
        self.global_decls.push(format!("fn {name}_and(i: u32, x: u32) {{ atomicAnd(&{name}[min(i, {last}u)], x); }}"));
        self.global_decls.push(format!("fn {name}_or(i: u32, x: u32) {{ atomicOr(&{name}[min(i, {last}u)], x); }}"));
        let mut p = Ptr::new(PKind::Raw, "", rep_nat(), g.pointee);
        p.raw = Some(Box::new(RawPtr::root(&name)));
        self.global_vals.insert(g.id, Val::Ptr(p));
        self.vp_roots.push(name);
        self.vp_blocks.push(None);
        Ok(())
    }

    /// A Workgroup variable with 8 or 16-bit components as a raw array of atomic words that nothing selects at run time.
    pub(crate) fn declare_workgroup_packed(&mut self, g: &Global) -> R<()> {
        let name = self.var_name(g.id, "v");
        self.declare_packed_words(g, &name).map(|_| ())
    }

    /// The variable `name` of a Workgroup `g` as the raw array of atomic words `declare_workgroup_packed` declares: the number of words.
    pub(crate) fn declare_packed_words(&mut self, g: &Global, name: &str) -> R<i64> {
        self.wg_raw_names.push(name.to_string());
        let words = ((self.wg_layout(g.pointee)?.0 + 3) / 4).max(1);
        let last = words - 1;
        self.global_decls.push(format!("var<workgroup> {name}: array<atomic<u32>, {words}>;"));
        self.global_decls.push(format!("fn {name}_ld(i: u32) -> u32 {{ return atomicLoad(&{name}[min(i, {last}u)]); }}"));
        self.global_decls.push(format!("fn {name}_st(i: u32, x: u32) {{ atomicStore(&{name}[min(i, {last}u)], x); }}"));
        self.global_decls.push(format!("fn {name}_and(i: u32, x: u32) {{ atomicAnd(&{name}[min(i, {last}u)], x); }}"));
        self.global_decls.push(format!("fn {name}_or(i: u32, x: u32) {{ atomicOr(&{name}[min(i, {last}u)], x); }}"));
        let mut p = Ptr::new(PKind::Raw, "", rep_nat(), g.pointee);
        p.raw = Some(Box::new(RawPtr::root(name)));
        self.global_vals.insert(g.id, Val::Ptr(p));
        Ok(words)
    }

    /// OpPtrEqual, OpPtrNotEqual and OpPtrDiff.
    pub(crate) fn vp_compare(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let (a, b) = (self.vp_operand(w[2])?, self.vp_operand(w[3])?);
        if ins.op == Op::PtrDiff {
            let SType::Pointer { pointee, .. } = self.t(self.type_of(w[2])?)? else { return fail("OpPtrDiff needs pointers") };
            let stride = match self.result_types.get(&w[2]).and_then(|t| self.pointer_stride(*t)) {
                Some(s) => i64::from(s),
                // (Untyped pointers have no element: the difference is in bytes.)
                None if pointee == UNTYPED => 1,
                None => self.vp_pointee_size(pointee)?,
            };
            let d = format!("(i32({a}) - i32({b})) / {stride}i");
            let c = self.to_result(&d, crate::types::ScalarKind::Int, rt)?;
            return self.def(id, rt, &c);
        }
        let op = if ins.op == Op::PtrEqual { "==" } else { "!=" };
        self.def(id, rt, &format!("({a} {op} {b})"))
    }

    /// The accessors that pick the buffer: declared once the module used a variable pointer.
    pub(crate) fn vp_dispatchers(&self) -> Vec<String> {
        if !self.vp_used {
            return Vec::new();
        }
        let word_bits = 30 - self.vp_bits;
        let mask = format!("0x{:x}u", (1u64 << word_bits) - 1);
        let arms = |f: &dyn Fn(&str) -> String, default: &str, only_writable: bool| -> String {
            let mut s = String::new();
            for (slot, v) in self.vp_roots.iter().enumerate() {
                if only_writable && self.vp_blocks[slot].as_ref().is_some_and(|b| b.borrow().readonly) {
                    continue;
                }
                s.push_str(&format!("    case {slot}u: {{ {} }}\n", f(v)));
            }
            if self.vp_arena && !(only_writable && !self.bda_writes) {
                s.push_str(&format!("    case {}u: {{ {} }}\n", self.vp_roots.len(), f(BDA)));
            }
            s.push_str(&format!("    default: {{ {default} }}\n"));
            s
        };
        let sw = format!("switch (i >> {word_bits}u) {{\n");
        let mut out = Vec::new();
        out.push(format!("fn {VPD}_ld(i: u32) -> u32 {{\n  {sw}{}  }}\n}}", arms(&|v| format!("return {v}_ld(i & {mask});"), "return 0u;", false)));
        if self.vp_stores {
            out.push(format!("fn {VPD}_st(i: u32, x: u32) {{\n  {sw}{}  }}\n}}", arms(&|v| format!("{v}_st(i & {mask}, x);"), "", true)));
            out.push(format!("fn {VPD}_and(i: u32, x: u32) {{\n  {sw}{}  }}\n}}", arms(&|v| format!("{v}_and(i & {mask}, x);"), "", true)));
            out.push(format!("fn {VPD}_or(i: u32, x: u32) {{\n  {sw}{}  }}\n}}", arms(&|v| format!("{v}_or(i & {mask}, x);"), "", true)));
        }
        for (name, f) in &self.vp_atomics {
            let params = if f.args == 0 { "i: u32".to_string() } else if f.args == 1 { "i: u32, x: u32".to_string() } else { "i: u32, c: u32, x: u32".to_string() };
            let call = |v: &str| {
                let rf = format!("&{v}[i & {mask}]");
                if self.features.robust_buffers {
                    // The block's own wrapper checks the range.
                    let at = format!("i & {mask}");
                    return match (*name, f.args) {
                        ("atomicLoad", _) => format!("return {v}_atomicLoad({at});"),
                        ("atomicStore", _) => format!("{v}_atomicStore({at}, x);"),
                        ("atomicCompareExchangeWeak", _) => format!("let r = {v}_atomicCompareExchangeWeak({at}, c, x); return vec2<u32>(r.old_value, select(0u, 1u, r.exchanged));"),
                        (n, 1) => format!("return {v}_{n}({at}, x);"),
                        (n, _) => format!("return {v}_{n}({at});"),
                    };
                }
                match (*name, f.args) {
                    ("atomicLoad", _) => format!("return atomicLoad({rf});"),
                    ("atomicStore", _) => format!("atomicStore({rf}, x);"),
                    ("atomicCompareExchangeWeak", _) => format!("let r = atomicCompareExchangeWeak({rf}, c, x); return vec2<u32>(r.old_value, select(0u, 1u, r.exchanged));"),
                    (n, 1) => format!("return {n}({rf}, x);"),
                    (n, _) => format!("return {n}({rf});"),
                }
            };
            let ret = match *name {
                "atomicStore" => String::new(),
                "atomicCompareExchangeWeak" => " -> vec2<u32>".to_string(),
                _ => " -> u32".to_string(),
            };
            let default = if ret.is_empty() { "" } else if f.args == 2 { "return vec2<u32>(0u, 0u);" } else { "return 0u;" };
            out.push(format!("fn {VPD}_{name}({params}){ret} {{\n  {sw}{}  }}\n}}", arms(&call, default, true)));
        }
        out
    }
}

/// An atomic function the dispatchers wrap: how many operands besides the index it takes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VpAtomic {
    pub args: u8,
}
