//! SPV_NV_raw_access_chains (VK_NV_raw_access_chains): `OpRawAccessChainNV` addresses a storage buffer by bytes,
//! `Base + Byte stride * Element index + Byte offset`, the way a structured or byte address buffer is addressed. The
//! result is a location in a raw block ([`RawPtr`]), so a load or store through it assembles the value from the words
//! the byte offset names (see `raw.rs`).
//!
//! A module that declares the capability keeps all its blocks as raw word arrays. The robustness operands bound the
//! accesses by the range of the descriptor ([`ChainGuard`]): `RobustnessPerComponentNV` makes each scalar of the value out
//! of bounds by itself (a read gives zero, a write does nothing), `RobustnessPerElementNV` the whole access when the element
//! (`Byte stride` bytes from `Byte stride * Element index`) ends past the range.
use crate::spirv::spirv::Instruction;
use crate::translator::stage_types::SpirvEnv;

use super::base::SpirvFrontend;
use super::ir::*;
use super::varptr::{BDA, VPD};

pub(crate) const CAP_RAW_ACCESS_CHAINS: u32 = 5414;

/// The bits of the `Raw Access Chain Operands` mask.
const ROBUSTNESS_PER_COMPONENT: u32 = 0x1;
const ROBUSTNESS_PER_ELEMENT: u32 = 0x2;

/// The code of an index operand as a WGSL `u32`: its value when it is a constant.
fn as_u32((c, code): &(Option<i64>, String)) -> String {
    match c {
        Some(n) if *n >= 0 => format!("{n}u"),
        _ => format!("u32({code})"),
    }
}

impl SpirvFrontend {
    /// Whether the module declares the capability: all of its blocks are then raw word arrays.
    pub(crate) fn raw_chain_mode(&self) -> bool {
        self.env == SpirvEnv::Vulkan && self.caps.contains(&CAP_RAW_ACCESS_CHAINS)
    }

    pub(crate) fn raw_access_chain(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        if w.len() < 6 {
            return fail("OpRawAccessChainNV needs a base, a stride, an index and an offset");
        }
        let SType::Pointer { pointee, .. } = self.t(w[0])? else { return fail("OpRawAccessChainNV: the result is not a pointer") };
        let base = self.ptr_of(w[2])?;
        let operands = (self.index_code(w[3])?, self.index_code(w[4])?, self.index_code(w[5])?);
        let mask = w.get(6).copied().unwrap_or(0);
        let p = self.raw_chain_ptr(&base, pointee, &operands, mask)?;
        self.values.insert(w[1], Val::Ptr(p));
        Ok(())
    }

    /// The pointer to `ty` that `OpRawAccessChainNV` makes from `base` with `(stride, index, offset)`.
    fn raw_chain_ptr(&mut self, base: &Ptr, ty: u32, operands: &Operands, mask: u32) -> R<Ptr> {
        // A dynamically indexed array of blocks: the chain is made on each of the blocks.
        if base.kind == PKind::Sel {
            let Some(sel) = base.sel.as_ref() else { return fail("internal: selected pointer without options") };
            let mut opts = Vec::new();
            for o in &sel.opts {
                opts.push(self.raw_chain_ptr(o, ty, operands, mask)?);
            }
            let mut q = base.clone();
            q.ty = ty;
            q.sel = Some(Box::new(SelPtr { idx: sel.idx.clone(), opts }));
            return Ok(q);
        }
        let Some(rp) = base.raw.as_deref().filter(|_| base.kind == PKind::Raw) else { return fail("OpRawAccessChainNV needs a pointer into a storage buffer") };
        let (stride, index, offset) = operands;
        let (off_c, off) = match (rp.off_c, stride.0, index.0, offset.0) {
            (Some(b), Some(s), Some(i), Some(o)) if s >= 0 && i >= 0 && o >= 0 => {
                let v = b + s * i + o;
                (Some(v), format!("{v}u"))
            }
            _ => (None, format!("({} + {} * {} + {})", rp.off, as_u32(stride), as_u32(index), as_u32(offset))),
        };
        let mut child = rp.clone();
        child.off = off;
        child.off_c = off_c;
        // (The layout decorations of the members the base was reached through do not apply to the new location.)
        child.ms = None;
        child.rm = false;
        child.cstride = None;
        child.guard = self.raw_chain_guard(rp, operands, mask).map(Box::new);
        let mut q = Ptr::new(PKind::Raw, "", rep_nat(), ty);
        q.raw = Some(Box::new(child));
        q.readonly = base.readonly;
        q.block = base.block.clone();
        q.image = base.image.clone();
        Ok(q)
    }

    /// What bounds the accesses through a chain from `rp`: the range of the descriptor, when the block has one the stage can
    /// read (a device address has none).
    fn raw_chain_guard(&self, rp: &RawPtr, (stride, index, _): &Operands, mask: u32) -> Option<ChainGuard> {
        if mask & (ROBUSTNESS_PER_COMPONENT | ROBUSTNESS_PER_ELEMENT) == 0 || !self.features.robust_buffers {
            return None;
        }
        let (origin, range) = match &rp.extent {
            Some((start, range)) => (start.clone(), range.clone()),
            None if rp.var == BDA || rp.var == VPD => return None,
            None => ("0u".to_string(), format!("{}_bytes()", rp.var)),
        };
        // (Without a stride the element is the access itself: each of its scalars is checked.)
        let element_end = (mask & ROBUSTNESS_PER_ELEMENT != 0 && stride.0 != Some(0))
            .then(|| format!("({} + ({} + 1u) * {})", rp.off, as_u32(index), as_u32(stride)));
        Some(ChainGuard { origin, range, element_end })
    }
}

type Operands = ((Option<i64>, String), (Option<i64>, String), (Option<i64>, String));

impl RawPtr {
    /// Whether the `bytes` bytes at the location are within the range of the descriptor, as a WGSL `bool`; none when each
    /// scalar is not checked by itself.
    pub(crate) fn component_in_range(&self, bytes: i64) -> Option<String> {
        let g = self.guard.as_deref().filter(|g| g.element_end.is_none())?;
        let at = if g.origin == "0u" { self.off.clone() } else { format!("({} - {})", self.off, g.origin) };
        Some(format!("({at} + {bytes}u <= {})", g.range))
    }

    /// Whether the element of the access ends within the range of the descriptor, as a WGSL `bool`; none when each scalar is
    /// checked by itself.
    pub(crate) fn element_in_range(&self) -> Option<String> {
        let g = self.guard.as_deref()?;
        let end = g.element_end.as_ref()?;
        let at = if g.origin == "0u" { end.clone() } else { format!("({end} - {})", g.origin) };
        Some(format!("({at} <= {})", g.range))
    }
}
