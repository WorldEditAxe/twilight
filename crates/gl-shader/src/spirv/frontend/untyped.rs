//! Untyped pointers (SPV_KHR_untyped_pointers). A pointer of an untyped pointer type names no pointee: the instruction that
//! reads or writes through it says what it accesses, and the access chains name the type they start from.
//!
//! A module that declares the capability keeps all of its blocks as raw word arrays and treats its pointers like variable
//! pointers (`varptr.rs`), so every untyped pointer is a [`RawPtr`], a byte offset into one of those arrays. What this file
//! adds is the typing: the pointee type of a `Ptr` is whatever the last instruction asked for, and loads, stores, atomics and
//! cooperative matrix accesses retype the pointer to the type they transfer before going through the raw accessors.
use crate::spirv::spirv::{Decoration, Instruction, Op};
use crate::translator::stage_types::SpirvEnv;
use crate::types::ScalarKind;

use super::base::SpirvFrontend;
use super::ir::*;
use super::memory::Idx;

/// `UntypedPointersKHR`.
pub(crate) const CAP_UNTYPED_POINTERS: u32 = 4473;

impl SpirvFrontend {
    /// Whether the module declares the untyped pointers capability.
    pub(crate) fn untyped_mode(&self) -> bool {
        self.env == SpirvEnv::Vulkan && self.caps.contains(&CAP_UNTYPED_POINTERS)
    }

    /// Whether `ty` is an untyped pointer type.
    pub(crate) fn is_untyped_ptr_type(&self, ty: u32) -> bool {
        matches!(self.types.get(&ty), Some(SType::Pointer { pointee: UNTYPED, .. }))
    }

    /// `p` as a pointer to a value of `ty` (and so are the pointers it selects between).
    pub(crate) fn retyped(&self, p: &Ptr, ty: u32) -> Ptr {
        let mut q = p.clone();
        q.ty = ty;
        if let Some(sel) = &p.sel {
            q.sel = Some(Box::new(SelPtr { idx: sel.idx.clone(), opts: sel.opts.iter().map(|o| self.retyped(o, ty)).collect() }));
        }
        q
    }

    /// The type of the value `id`: an instruction's result, a constant or an undefined value.
    pub(crate) fn value_type(&self, id: u32) -> R<u32> {
        match self.result_types.get(&id).copied().or_else(|| self.consts.get(&id).map(|c| c.ty)).or_else(|| self.undefs.get(&id).copied()) {
            Some(t) => Ok(t),
            None => fail(format!("unknown type of id {id}")),
        }
    }

    /// The pointee of the typed pointer `id` (`None` for an untyped one).
    fn typed_pointee(&self, id: u32) -> Option<u32> {
        match self.types.get(self.result_types.get(&id)?) {
            Some(SType::Pointer { pointee, .. }) if *pointee != UNTYPED => Some(*pointee),
            _ => None,
        }
    }

    /// The pointer operand `id` of an access to a value of the type `ty`: an untyped pointer is retyped to it.
    pub(crate) fn ptr_for(&self, id: u32, ty: u32) -> R<Ptr> {
        let p = self.ptr_of(id)?;
        Ok(if self.result_types.get(&id).is_some_and(|t| self.is_untyped_ptr_type(*t)) { self.retyped(&p, ty) } else { p })
    }

    /// The instructions of the extension, and a pointer cast between pointer types. `false`: not one of those.
    pub(crate) fn emit_untyped(&mut self, ins: &Instruction) -> R<bool> {
        let w = &ins.w;
        match ins.op {
            Op::UntypedAccessChainKHR | Op::UntypedInBoundsAccessChainKHR => self.untyped_access_chain(ins)?,
            Op::UntypedPtrAccessChainKHR | Op::UntypedInBoundsPtrAccessChainKHR => self.untyped_ptr_access_chain(ins)?,
            Op::BufferPointerEXT => self.buffer_pointer(ins)?,
            Op::UntypedImageTexelPointerEXT => {
                let img = self.ptr_of(w[3])?;
                if img.kind != PKind::Handles {
                    return fail("OpUntypedImageTexelPointerEXT requires a pointer to an image");
                }
                let mut p = Ptr::new(PKind::Texel, "", rep_nat(), 0);
                p.texel = Some(Box::new(TexelPtr { img, coord: w[4], sample: w[5] }));
                self.values.insert(w[1], Val::Ptr(p));
            }
            Op::UntypedArrayLengthKHR => {
                let (rt, id) = (w[0], w[1]);
                let p = self.retyped(&self.ptr_of(w[3])?, w[2]);
                if p.kind != PKind::Raw {
                    return fail("OpUntypedArrayLengthKHR needs a pointer into a storage buffer");
                }
                let code = if self.is_int64(rt) {
                    self.raw_array_length64(&p, w[4])?
                } else {
                    let n = self.raw_array_length(&p, w[4])?;
                    self.to_result(&n, ScalarKind::Uint, rt)?
                };
                self.def(id, rt, &code)?;
            }
            // (A prefetch is a hint.)
            Op::UntypedPrefetchKHR => {}
            Op::CopyMemorySized => self.copy_memory_sized(ins)?,
            Op::Bitcast
                if matches!(self.types.get(&self.value_type(w[2])?), Some(SType::Pointer { .. })) && matches!(self.types.get(&w[0]), Some(SType::Pointer { .. })) =>
            {
                // The same location, seen as another type (the pointers into the device address space are converted by
                // `psb_convert`).
                let p = self.ptr_of(w[2])?;
                let Some(SType::Pointer { pointee, .. }) = self.types.get(&w[0]).cloned() else { return Ok(false) };
                let q = if pointee == UNTYPED { p } else { self.retyped(&p, pointee) };
                self.values.insert(w[1], Val::Ptr(q));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// OpUntypedAccessChainKHR: `base`, a pointer to `basetype`, followed by the indices into it.
    fn untyped_access_chain(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        // (An image or a sampler of a heap is a variable of its own: see `heap_resources`.)
        if self.globals.contains_key(&w[1]) {
            return Ok(());
        }
        if let Some(&first) = self.heap_alias.get(&w[1]) {
            let p = self.ptr_of(first)?;
            self.values.insert(w[1], Val::Ptr(p));
            return Ok(());
        }
        if let Some(&(array, ix)) = self.heap_arrays.get(&w[1]) {
            let idx = self.index_idx(ix)?;
            let base = self.ptr_of(array)?;
            let p = self.step(&base, &idx)?;
            self.values.insert(w[1], Val::Ptr(p));
            return Ok(());
        }
        let mut p = self.retyped(&self.ptr_of(w[3])?, w[2]);
        for ix in w.sub(4) {
            let idx = self.index_idx(*ix)?;
            p = self.step(&p, &idx)?;
        }
        self.values.insert(w[1], Val::Ptr(p));
        Ok(())
    }

    /// OpUntypedPtrAccessChainKHR: the first index steps over whole `basetype`s, as far apart as the ArrayStride of the base
    /// pointer's type says (the size of `basetype` otherwise), the others go into the type as in an access chain.
    fn untyped_ptr_access_chain(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let mut p = self.retyped(&self.ptr_of(w[3])?, w[2]);
        let stride = match self.result_types.get(&w[3]).and_then(|t| self.deco0(*t, Decoration::ArrayStride)) {
            Some(s) => i64::from(s),
            None => self.vp_pointee_size(w[2])?,
        };
        let idx = self.index_idx(w[4])?;
        let advanced = |this: &Self, q: &Ptr| -> R<Ptr> {
            let mut q = this.retyped(q, w[2]);
            let Some(rp) = q.raw.as_deref().cloned().filter(|_| q.kind == PKind::Raw) else {
                return fail("OpUntypedPtrAccessChainKHR needs a pointer into memory of explicit layout");
            };
            q.raw = Some(Box::new(rp.plus_idx(&idx, stride)));
            Ok(q)
        };
        // (An element of an array of blocks picked at run time: each of them advances.)
        if let Some(sel) = p.sel.as_deref().cloned().filter(|_| p.kind == PKind::Sel) {
            let opts = sel.opts.iter().map(|o| advanced(self, o)).collect::<R<Vec<_>>>()?;
            p.sel = Some(Box::new(SelPtr { idx: sel.idx, opts }));
        } else {
            p = advanced(self, &p)?;
        }
        for ix in w.sub(5) {
            let idx = self.index_idx(*ix)?;
            p = self.step(&p, &idx)?;
        }
        self.values.insert(w[1], Val::Ptr(p));
        Ok(())
    }

    /// OpCopyMemorySized: `size` bytes from one location of a raw block to another, byte by byte (the locations are not
    /// aligned to anything the operands say).
    fn copy_memory_sized(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (dst, src) = (self.ptr_of(w[0])?, self.ptr_of(w[1])?);
        let (Some(d), Some(s)) = (dst.raw.as_deref().cloned().filter(|_| dst.kind == PKind::Raw), src.raw.as_deref().cloned().filter(|_| src.kind == PKind::Raw)) else {
            return fail("OpCopyMemorySized needs pointers into memory of explicit layout");
        };
        if dst.readonly {
            return fail("cannot write to a read-only variable");
        }
        if let Some(b) = &dst.block {
            if b.borrow().kind == crate::translator::stage_types::BlockKind::Ubo {
                return fail("cannot write to a uniform block");
            }
            b.borrow_mut().written = true;
        }
        if d.var == super::varptr::VPD {
            self.vp_mark_written();
        }
        if d.var == super::varptr::BDA {
            self.bda_writes = true;
        }
        let size = self.as_kind(w[2], ScalarKind::Uint)?;
        let (k, b) = (self.tr.fresh("ck"), self.tr.fresh("cb"));
        let (so, dof) = (s.plus_idx(&Idx { c: None, code: k.clone(), wide: None }, 1), d.plus_idx(&Idx { c: None, code: k.clone(), wide: None }, 1));
        self.emit(&format!("for (var {k} = 0u; {k} < {size}; {k}++) {{"));
        self.emit(&format!("  let {b} = (({}_ld({}) >> {}) & 0xffu);", s.var, so.word(0), so.shift(0)));
        self.emit(&format!("  {}_and({}, ~(0xffu << {}));", d.var, dof.word(0), dof.shift(0)));
        self.emit(&format!("  {}_or({}, ({b} << {}));", d.var, dof.word(0), dof.shift(0)));
        self.emit("}");
        Ok(())
    }

    /// The type OpCopyMemory transfers: the pointee of the target or of the source, whichever is typed.
    pub(crate) fn copy_type(&self, dst: u32, src: u32) -> R<u32> {
        match self.typed_pointee(dst).or_else(|| self.typed_pointee(src)) {
            Some(t) => Ok(t),
            None => fail("OpCopyMemory between untyped pointers"),
        }
    }
}
