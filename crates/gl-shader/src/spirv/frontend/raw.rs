//! Raw word-array blocks (Vulkan environment): a block whose explicit layout WGSL cannot express (8/16-bit members,
//! scalar block layout, std430 arrays inside a uniform block) is a plain array of 32-bit words. A pointer into it is a
//! byte offset; loads and stores assemble the value from the words the explicit Offset / ArrayStride / MatrixStride
//! decorations name, through the accessors the embedder declares next to the variable (`<var>_ld(word)`,
//! `<var>_st(word, value)`, `<var>_and(word, mask)` and `<var>_or(word, bits)`).
//!
//! 8- and 16-bit integers are kept as their sign- or zero-extended 32-bit values, and 16-bit floats as the `f32` they
//! are exactly equal to; the accessors' users convert at the memory boundary.
use crate::spirv::spirv::{Decoration, Instruction, Op};
use crate::translator::stage_types::BlockKind;
use crate::types::ScalarKind;

use super::base::SpirvFrontend;
use super::ir::*;
use super::memory::Idx;
use super::narrow::Narrow;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Sc {
    Sint,
    Uint,
    Float,
}

/// The helper functions of 64-bit byte offsets (a WGSL `vec2<u32>`, `x` the low word) that a module with
/// `TranslateFeatures::wide_indexing` uses: `_wp_add` (wrapping), `_wp_addmul` (`a + idx * stride`, the 64-bit index in two words),
/// `_wp_word` (the word index of a byte offset, `0xffffffff` for one past the 16 GiB a block's 32-bit word index reaches, which no
/// block holds), and the array length of a block (`_wp_arrlen`: the whole elements between a byte offset and the end of the
/// block's words).
pub(crate) const WIDE_HELPERS: &str = "fn _wp_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.x + b.x;
  return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}
fn _wp_mul32(a: u32, b: u32) -> vec2<u32> {
  let al = a & 0xffffu; let ah = a >> 16u; let bl = b & 0xffffu; let bh = b >> 16u;
  let ll = al * bl; let lh = al * bh; let hl = ah * bl; let hh = ah * bh;
  let mid = (ll >> 16u) + (lh & 0xffffu) + (hl & 0xffffu);
  return vec2<u32>((ll & 0xffffu) | (mid << 16u), hh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u));
}
fn _wp_addmul(a: vec2<u32>, il: u32, ih: u32, s: u32) -> vec2<u32> {
  let p = _wp_mul32(il, s);
  return _wp_add(a, vec2<u32>(p.x, p.y + ih * s));
}
fn _wp_word(a: vec2<u32>, d: u32) -> u32 {
  let b = _wp_add(a, vec2<u32>(d, 0u));
  if (b.y >= 4u) { return 0xffffffffu; }
  return (b.x >> 2u) | (b.y << 30u);
}
fn _wp_arrlen(words: u32, off: vec2<u32>, stride: u32) -> u32 {
  let total = vec2<u32>(words << 2u, words >> 30u);
  if (off.y > total.y || (off.y == total.y && off.x >= total.x)) { return 0u; }
  let lo = total.x - off.x;
  let n = vec2<u32>(lo, total.y - off.y - select(0u, 1u, total.x < off.x));
  if (n.y == 0u) { return n.x / stride; }
  if (n.y >= stride) { return 0xffffffffu; }
  var r = n.y;
  var q = 0u;
  for (var i = 0u; i < 32u; i++) {
    let carry = r >> 31u;
    r = (r << 1u) | ((n.x >> (31u - i)) & 1u);
    q = q << 1u;
    if (carry != 0u || r >= stride) { r = r - stride; q = q | 1u; }
  }
  return q;
}
fn _wp_arrlen64(words: u32, off: vec2<u32>, stride: u32) -> vec2<u32> {
  let total = vec2<u32>(words << 2u, words >> 30u);
  if (off.y > total.y || (off.y == total.y && off.x >= total.x)) { return vec2<u32>(0u, 0u); }
  let n = vec2<u32>(total.x - off.x, total.y - off.y - select(0u, 1u, total.x < off.x));
  var r = n.y % stride;
  var q = 0u;
  for (var i = 0u; i < 32u; i++) {
    let carry = r >> 31u;
    r = (r << 1u) | ((n.x >> (31u - i)) & 1u);
    q = q << 1u;
    if (carry != 0u || r >= stride) { r = r - stride; q = q | 1u; }
  }
  return vec2<u32>(q, n.y / stride);
}";

/// A constant byte count as a WGSL `vec2<u32>` of its two's complement words.
fn wide_const(v: i64) -> String {
    format!("vec2<u32>({}u, {}u)", v as u32, (v >> 32) as u32)
}

impl RawPtr {
    pub(crate) fn root(var: &str) -> RawPtr {
        RawPtr { var: var.to_string(), off: "0u".into(), off_c: Some(0), wide: None, ms: None, rm: false, cstride: None, extent: None, guard: None }
    }

    /// The whole 64-bit byte offset as a WGSL `vec2<u32>`.
    pub(crate) fn wide_expr(&self) -> String {
        match (&self.wide, self.off_c) {
            (Some(w), _) => w.clone(),
            (None, Some(c)) => wide_const(c),
            (None, None) => format!("vec2<u32>({}, 0u)", self.off),
        }
    }

    /// The offset as the argument of a helper function that takes it: a `vec2<u32>` in a module with 64-bit indexing, a `u32` otherwise.
    pub(crate) fn off_arg(&self, wide_mode: bool) -> String {
        if wide_mode {
            self.wide_expr()
        } else {
            self.off.clone()
        }
    }

    /// The location `bytes` further on.
    pub(crate) fn plus(&self, bytes: i64) -> RawPtr {
        let mut q = self.clone();
        if let Some(w) = &self.wide {
            if bytes != 0 {
                let w = format!("_wp_add({w}, {})", wide_const(bytes));
                q.off = format!("({w}).x");
                q.wide = Some(w);
            }
            return q;
        }
        match self.off_c {
            Some(c) => {
                q.off_c = Some(c.wrapping_add(bytes));
                q.off = format!("{}u", c.wrapping_add(bytes) as u32);
            }
            None if bytes == 0 => {}
            None if bytes < 0 => q.off = format!("({} - {}u)", self.off, -bytes),
            None => q.off = format!("({} + {bytes}u)", self.off),
        }
        q
    }

    /// The location of element `idx` of a sequence with the byte distance `stride`. A location that has a 64-bit offset, or an index
    /// that has two words, is advanced in 64 bits.
    pub(crate) fn plus_idx(&self, idx: &Idx, stride: i64) -> RawPtr {
        match idx.c {
            Some(c) => self.plus(c.wrapping_mul(stride)),
            None if idx.wide.is_some() || self.wide.is_some() => {
                let (lo, hi) = idx.wide.clone().unwrap_or_else(|| (format!("u32({})", idx.code), "0u".to_string()));
                let mut q = self.clone();
                let w = format!("_wp_addmul({}, {lo}, {hi}, {}u)", self.wide_expr(), stride as u32);
                q.off = format!("({w}).x");
                q.off_c = None;
                q.wide = Some(w);
                q
            }
            None => {
                let mut q = self.clone();
                q.off_c = None;
                q.off = format!("({} + u32({}) * {stride}u)", self.off, idx.code);
                q
            }
        }
    }

    /// The word holding the byte `d` bytes past the location.
    pub(crate) fn word(&self, d: i64) -> String {
        if let Some(w) = &self.wide {
            return if d >= 0 { format!("_wp_word({w}, {}u)", d as u32) } else { format!("_wp_word(_wp_add({w}, {}), 0u)", wide_const(d)) };
        }
        match self.off_c {
            Some(c) => {
                // (A location before the block or past the last word a 32-bit word index names holds no word.)
                let k = (c.wrapping_add(d)).div_euclid(4);
                if (0..0xffff_ffff).contains(&k) {
                    format!("{k}u")
                } else {
                    "0xffffffffu".to_string()
                }
            }
            None if d == 0 => format!("({} >> 2u)", self.off),
            None => format!("(({} + {d}u) >> 2u)", self.off),
        }
    }

    /// The bit offset, in its word, of the byte `d` bytes past the location.
    pub(crate) fn shift(&self, d: i64) -> String {
        match self.off_c {
            Some(c) => format!("{}u", (c.wrapping_add(d)).rem_euclid(4) * 8),
            None if d == 0 => format!("(({} & 3u) << 3u)", self.off),
            None => format!("((({} + {d}u) & 3u) << 3u)", self.off),
        }
    }
}

pub(crate) fn natural_matrix_stride(rows: i64, comp_bytes: i64) -> i64 {
    if rows == 2 {
        2 * comp_bytes
    } else {
        4 * comp_bytes
    }
}

impl SpirvFrontend {
    /// The features whose code reads the offset of a location as one word are not available in a module with 64-bit indexing (see
    /// `TranslateFeatures::wide_indexing`).
    pub(crate) fn wide_setup(&self, used: &[Global]) -> R<()> {
        if !self.features.wide_indexing {
            return Ok(());
        }
        if self.coopvec_mode() || self.raw_chain_mode() {
            return fail("64-bit indexing is not available with cooperative vectors or raw access chains");
        }
        if used.iter().any(|g| self.is_tensor_type(g.pointee) || self.heap_variable(g.id).is_some()) {
            return fail("64-bit indexing is not available with tensors or descriptor heaps");
        }
        Ok(())
    }

    /// Size in bytes and kind of a scalar type of a block.
    pub(crate) fn scalar_info(&self, ty: u32) -> R<(i64, Sc)> {
        match self.t(ty)? {
            SType::Int { width, signed } => Ok((i64::from(width / 8), if signed { Sc::Sint } else { Sc::Uint })),
            SType::Float { width } => Ok((i64::from(width / 8), Sc::Float)),
            // (A bool of workgroup memory of explicit layout is a word, 0 or 1; the loads and stores convert.)
            SType::Bool => Ok((4, Sc::Uint)),
            o => fail(format!("type {} cannot be stored in a block", o.k())),
        }
    }

    /// Whether the (struct) type holds 8/16-bit scalars or pointers into the device address space, which only a raw
    /// block can lay out.
    /// Whether the uniform block variable `var_id` is one the stage binds as a storage buffer (see
    /// `TranslateFeatures::uniform_storage`).
    pub(crate) fn uniform_stored_as_storage(&self, var_id: u32) -> bool {
        if self.features.uniform_storage.is_empty() {
            return false;
        }
        let set = self.deco0(var_id, Decoration::DescriptorSet).unwrap_or(0);
        let binding = self.deco0(var_id, Decoration::Binding).unwrap_or(0);
        self.features.uniform_storage.contains(set, binding)
    }

    pub(crate) fn has_narrow_scalars(&self, ty: u32) -> bool {
        if self.enter().is_err() {
            self.overflow.set(true);
            return false;
        }
        let r = match self.types.get(&ty) {
            Some(SType::Int { width, .. }) => *width == 8 || *width == 16,
            Some(SType::Float { width }) => *width == 16 || *width == 8,
            Some(SType::Pointer { sc: crate::spirv::spirv::StorageClass::PhysicalStorageBuffer, .. }) => true,
            Some(SType::Vector { comp, .. }) => self.has_narrow_scalars(*comp),
            Some(SType::Matrix { col, .. }) => self.has_narrow_scalars(*col),
            Some(SType::Array { elem, .. } | SType::RuntimeArray { elem }) => self.has_narrow_scalars(*elem),
            Some(SType::Struct { members }) => members.iter().any(|m| self.has_narrow_scalars(*m)),
            _ => false,
        };
        self.leave();
        r
    }

    /// Whether the explicit layout of `ty` is one WGSL accepts in the uniform address space (array strides multiples
    /// of 16, structures at 16-byte offsets followed by at least their size rounded up to 16).
    pub(crate) fn uniform_layout_ok(&mut self, ty: u32) -> R<bool> {
        self.enter()?;
        let r = self.uniform_layout_inner(ty);
        self.leave();
        r
    }

    fn uniform_layout_inner(&mut self, ty: u32) -> R<bool> {
        Ok(match self.t(ty)? {
            SType::Array { elem, .. } | SType::RuntimeArray { elem } => {
                let stride = self.deco0(ty, Decoration::ArrayStride).map(i64::from);
                if let Some(s) = stride {
                    if s % 16 != 0 {
                        return Ok(false);
                    }
                }
                self.uniform_layout_ok(elem)?
            }
            SType::Struct { members } => {
                for (i, m) in members.iter().enumerate() {
                    if !self.uniform_layout_ok(*m)? {
                        return Ok(false);
                    }
                    if matches!(self.t(*m)?, SType::Struct { .. }) {
                        let off = self.member_deco0(ty, i, Decoration::Offset).map(i64::from).unwrap_or(0);
                        if off % 16 != 0 {
                            return Ok(false);
                        }
                        if i + 1 < members.len() {
                            let end = off + self.explicit_end(*m)?;
                            let next = self.member_deco0(ty, i + 1, Decoration::Offset).map(i64::from).unwrap_or(0);
                            if next < (end + 15) / 16 * 16 {
                                return Ok(false);
                            }
                        }
                    }
                }
                true
            }
            _ => true,
        })
    }

    // ===========================================================================
    // Loads

    pub(crate) fn raw_scalar_load(&self, p: &RawPtr, ty: u32) -> R<String> {
        let v = self.raw_scalar_load_inner(p, ty)?;
        // (A scalar of an access through a raw access chain that is out of the descriptor's range reads as zero.)
        match p.component_in_range(self.scalar_info(ty)?.0) {
            Some(inside) => Ok(format!("select({}(), {v}, {inside})", self.raw_scalar_wgsl_type(ty)?)),
            None => Ok(v),
        }
    }

    /// The WGSL type of the value `raw_scalar_load` gives for the scalar type `ty`.
    fn raw_scalar_wgsl_type(&self, ty: u32) -> R<&'static str> {
        let (bytes, sc) = self.scalar_info(ty)?;
        Ok(match (self.t(ty)?, bytes, sc) {
            (SType::Bool, _, _) => "bool",
            (_, 8, _) => "vec2<u32>",
            (_, _, Sc::Float) => "f32",
            (_, _, Sc::Sint) => "i32",
            (_, _, Sc::Uint) => "u32",
        })
    }

    fn raw_scalar_load_inner(&self, p: &RawPtr, ty: u32) -> R<String> {
        let (bytes, sc) = self.scalar_info(ty)?;
        let v = &p.var;
        if matches!(self.t(ty)?, SType::Bool) {
            return Ok(format!("({v}_ld({}) != 0u)", p.word(0)));
        }
        Ok(match bytes {
            4 => {
                let w = format!("{v}_ld({})", p.word(0));
                match sc {
                    Sc::Float => format!("bitcast<f32>({w})"),
                    Sc::Sint => format!("bitcast<i32>({w})"),
                    Sc::Uint => w,
                }
            }
            8 => format!("vec2<u32>({v}_ld({}), {v}_ld({}))", p.word(0), p.word(4)),
            2 => {
                let h = format!("(({v}_ld({}) >> {}) & 0xffffu)", p.word(0), p.shift(0));
                match sc {
                    Sc::Float => Self::float_from_bits(self.narrow_of(ty).map_or(Narrow::F16, |n| n.0), &h),
                    Sc::Uint => h,
                    Sc::Sint => format!("(bitcast<i32>({h} << 16u) >> 16u)"),
                }
            }
            1 => {
                let b = format!("(({v}_ld({}) >> {}) & 0xffu)", p.word(0), p.shift(0));
                match sc {
                    Sc::Uint => b,
                    Sc::Float => Self::float_from_bits(self.narrow_of(ty).map_or(Narrow::E5m2, |n| n.0), &b),
                    Sc::Sint => format!("(bitcast<i32>({b} << 24u) >> 24u)"),
                }
            }
            _ => return fail("unsupported scalar width in a block"),
        })
    }

    /// The value of type `ty` at `p`, as a WGSL expression of its natural type.
    pub(crate) fn raw_load(&mut self, p: &RawPtr, ty: u32) -> R<String> {
        self.enter()?;
        let r = self.raw_load_inner(p, ty);
        self.leave();
        r
    }

    fn raw_load_inner(&mut self, p: &RawPtr, ty: u32) -> R<String> {
        match self.t(ty)? {
            SType::Int { .. } | SType::Float { .. } | SType::Bool => self.raw_scalar_load(p, ty),
            SType::Vector { comp, n } => {
                let (bytes, _) = self.scalar_info(comp)?;
                let step = p.cstride.unwrap_or(bytes);
                let mut parts = Vec::new();
                for k in 0..n {
                    parts.push(self.raw_scalar_load(&p.plus(k * step), comp)?);
                }
                Ok(format!("{}({})", self.wt(ty)?, parts.join(", ")))
            }
            SType::Matrix { col, n } => {
                let SType::Vector { comp, n: rows } = self.t(col)? else { return fail("internal: matrix of non-vectors") };
                let (cs, _) = self.scalar_info(comp)?;
                let ms = p.ms.unwrap_or_else(|| natural_matrix_stride(rows, cs));
                let mut cols = Vec::new();
                for c in 0..n {
                    if p.rm {
                        let mut parts = Vec::new();
                        for r in 0..rows {
                            parts.push(self.raw_scalar_load(&p.plus(r * ms + c * cs), comp)?);
                        }
                        cols.push(format!("{}({})", self.wt(col)?, parts.join(", ")));
                    } else {
                        let mut q = p.plus(c * ms);
                        q.cstride = None;
                        cols.push(self.raw_load(&q, col)?);
                    }
                }
                Ok(format!("{}({})", self.wt(ty)?, cols.join(", ")))
            }
            SType::Array { .. } | SType::Struct { .. } => {
                let name = self.raw_helper(p, ty, false)?;
                Ok(format!("{name}({})", p.off_arg(self.features.wide_indexing)))
            }
            SType::RuntimeArray { .. } => fail("runtime-sized arrays cannot be loaded or stored as a whole"),
            // A device address: the low word is the arena offset (see `varptr.rs`).
            SType::Pointer { sc: crate::spirv::spirv::StorageClass::PhysicalStorageBuffer, .. } => Ok(format!("{}_ld({})", p.var, p.word(0))),
            o => fail(format!("type {} cannot be stored in a block", o.k())),
        }
    }

    // ===========================================================================
    // Stores

    pub(crate) fn raw_scalar_store(&mut self, p: &RawPtr, ty: u32, v: &str, out: &mut Vec<String>) -> R<()> {
        let Some(inside) = p.component_in_range(self.scalar_info(ty)?.0) else { return self.raw_scalar_store_inner(p, ty, v, out) };
        // (A scalar of an access through a raw access chain that is out of the descriptor's range is not written.)
        out.push(format!("if ({inside}) {{"));
        self.raw_scalar_store_inner(p, ty, v, out)?;
        out.push("}".to_string());
        Ok(())
    }

    fn raw_scalar_store_inner(&mut self, p: &RawPtr, ty: u32, v: &str, out: &mut Vec<String>) -> R<()> {
        let (bytes, sc) = self.scalar_info(ty)?;
        let var = &p.var;
        if matches!(self.t(ty)?, SType::Bool) {
            out.push(format!("{var}_st({}, select(0u, 1u, {v}));", p.word(0)));
            return Ok(());
        }
        match bytes {
            4 => {
                let u = if sc == Sc::Uint { v.to_string() } else { format!("bitcast<u32>({v})") };
                out.push(format!("{var}_st({}, {u});", p.word(0)));
            }
            8 => {
                let t = self.tr.fresh("rs");
                out.push(format!("let {t} = {v};"));
                out.push(format!("{var}_st({}, {t}.x);", p.word(0)));
                out.push(format!("{var}_st({}, {t}.y);", p.word(4)));
            }
            2 | 1 => {
                let mask = if bytes == 2 { "0xffffu" } else { "0xffu" };
                let bits = match sc {
                    Sc::Float => Self::float_to_bits(self.narrow_of(ty).map_or(if bytes == 2 { Narrow::F16 } else { Narrow::E5m2 }, |n| n.0), v),
                    Sc::Sint => format!("(bitcast<u32>({v}) & {mask})"),
                    Sc::Uint => format!("({v} & {mask})"),
                };
                let sh = p.shift(0);
                out.push(format!("{var}_and({}, ~({mask} << {sh}));", p.word(0)));
                out.push(format!("{var}_or({}, ({bits} << {sh}));", p.word(0)));
            }
            _ => return fail("unsupported scalar width in a block"),
        }
        Ok(())
    }

    /// Statements storing the value `v` (a WGSL expression of the natural type of `ty`) at `p`.
    pub(crate) fn raw_store(&mut self, p: &RawPtr, ty: u32, v: &str, out: &mut Vec<String>) -> R<()> {
        self.enter()?;
        let r = self.raw_store_inner(p, ty, v, out);
        self.leave();
        r
    }

    fn raw_store_inner(&mut self, p: &RawPtr, ty: u32, v: &str, out: &mut Vec<String>) -> R<()> {
        match self.t(ty)? {
            SType::Int { .. } | SType::Float { .. } | SType::Bool => self.raw_scalar_store(p, ty, v, out),
            SType::Vector { comp, n } => {
                let (bytes, _) = self.scalar_info(comp)?;
                let step = p.cstride.unwrap_or(bytes);
                let t = self.tr.fresh("rs");
                out.push(format!("let {t} = {v};"));
                for k in 0..n {
                    self.raw_scalar_store(&p.plus(k * step), comp, &format!("{t}[{k}]"), out)?;
                }
                Ok(())
            }
            SType::Matrix { col, n } => {
                let SType::Vector { comp, n: rows } = self.t(col)? else { return fail("internal: matrix of non-vectors") };
                let (cs, _) = self.scalar_info(comp)?;
                let ms = p.ms.unwrap_or_else(|| natural_matrix_stride(rows, cs));
                let t = self.tr.fresh("rs");
                out.push(format!("let {t} = {v};"));
                for c in 0..n {
                    if p.rm {
                        for r in 0..rows {
                            self.raw_scalar_store(&p.plus(r * ms + c * cs), comp, &format!("{t}[{c}][{r}]"), out)?;
                        }
                    } else {
                        let mut q = p.plus(c * ms);
                        q.cstride = None;
                        self.raw_store(&q, col, &format!("{t}[{c}]"), out)?;
                    }
                }
                Ok(())
            }
            SType::Array { elem, .. } if self.big_consts.contains_key(v) => {
                let name = self.raw_big_store_helper(p, elem, v)?;
                out.push(format!("{name}({});", p.off_arg(self.features.wide_indexing)));
                Ok(())
            }
            SType::Array { .. } | SType::Struct { .. } => {
                let name = self.raw_helper(p, ty, true)?;
                out.push(format!("{name}({}, {v});", p.off_arg(self.features.wide_indexing)));
                Ok(())
            }
            SType::RuntimeArray { .. } => fail("runtime-sized arrays cannot be loaded or stored as a whole"),
            SType::Pointer { sc: crate::spirv::spirv::StorageClass::PhysicalStorageBuffer, .. } => {
                out.push(format!("{}_st({}, {v});", p.var, p.word(0)));
                out.push(format!("{}_st({}, {}u);", p.var, p.word(4), super::varptr::BDA_ADDRESS_HIGH));
                Ok(())
            }
            o => fail(format!("type {} cannot be stored in a block", o.k())),
        }
    }

    /// The location the offset parameter `o` of a helper function names: a `u32`, or a `vec2<u32>` in a module with 64-bit indexing.
    fn helper_base(&self, p: &RawPtr) -> RawPtr {
        let (off, wide) = if self.features.wide_indexing { ("o.x".to_string(), Some("o".to_string())) } else { ("o".to_string(), None) };
        RawPtr { var: p.var.clone(), off, off_c: None, wide, ms: p.ms, rm: p.rm, cstride: p.cstride, extent: p.extent.clone(), guard: None }
    }

    /// The helper function `fn(offset)` storing a constant array too long for a WGSL array type (see `big_const`), a chunk of
    /// its items at a time.
    fn raw_big_store_helper(&mut self, p: &RawPtr, elem: u32, name: &str) -> R<String> {
        let key = format!("{}|{name}|{:?}|{}|{:?}|big", p.var, p.ms, p.rm, p.cstride);
        if let Some(n) = self.raw_helpers.get(&key) {
            return Ok(n.clone());
        }
        let id = self.big_consts[name];
        let Some(array_ty) = self.consts.get(&id).map(|c| c.ty) else { return fail("internal: no constant for a long array") };
        let Some(stride) = self.deco0(array_ty, Decoration::ArrayStride) else { return fail("an array in a raw block needs an ArrayStride") };
        let CVal::A(items) = self.consts[&id].v.clone() else { return fail("internal: a long array constant without items") };
        let helper = format!("spvRawSt{}", self.counter);
        self.counter += 1;
        self.raw_helpers.insert(key, helper.clone());
        let base = self.helper_base(p);
        let oty = if self.features.wide_indexing { "vec2<u32>" } else { "u32" };
        let mut body = String::new();
        let per_chunk = self.chunk_items(elem);
        for (k, chunk) in items.chunks(per_chunk).enumerate() {
            let e = base.plus_idx(&Idx { c: None, code: format!("(i + {}u)", k * per_chunk), wide: None }, i64::from(stride));
            let mut st = Vec::new();
            let item = self.big_item(name, elem, k, "i");
            self.raw_store(&e, elem, &item, &mut st)?;
            body.push_str(&format!("  for (var i = 0u; i < {}u; i++) {{\n    {}\n  }}\n", chunk.len(), st.join("\n    ")));
        }
        self.struct_defs.push(format!("fn {helper}(o: {oty}) {{\n{body}}}"));
        Ok(helper)
    }

    /// The helper function loading (`fn(offset) -> value`) or storing (`fn(offset, value)`) a whole array or structure.
    fn raw_helper(&mut self, p: &RawPtr, ty: u32, store: bool) -> R<String> {
        let key = format!("{}|{ty}|{:?}|{}|{:?}|{store}", p.var, p.ms, p.rm, p.cstride);
        if let Some(n) = self.raw_helpers.get(&key) {
            return Ok(n.clone());
        }
        let name = format!("spvRaw{}{}", if store { "St" } else { "Ld" }, self.counter);
        self.counter += 1;
        self.raw_helpers.insert(key, name.clone());
        let nat = self.wt(ty)?;
        let base = self.helper_base(p);
        let oty = if self.features.wide_indexing { "vec2<u32>" } else { "u32" };
        let body = match self.t(ty)? {
            SType::Array { elem, len } => {
                let Some(stride) = self.deco0(ty, Decoration::ArrayStride) else { return fail("an array in a raw block needs an ArrayStride") };
                let e = base.plus_idx(&Idx { c: None, code: "i".to_string(), wide: None }, i64::from(stride));
                if !store {
                    let l = self.raw_load(&e, elem)?;
                    format!("fn {name}(o: {oty}) -> {nat} {{\n  var r: {nat};\n  for (var i = 0u; i < {len}u; i++) {{\n    r[i] = {l};\n  }}\n  return r;\n}}")
                } else {
                    let mut st = Vec::new();
                    self.raw_store(&e, elem, "v[i]", &mut st)?;
                    format!("fn {name}(o: {oty}, v: {nat}) {{\n  for (var i = 0u; i < {len}u; i++) {{\n    {}\n  }}\n}}", st.join("\n    "))
                }
            }
            SType::Struct { members } => {
                let fns = self.field_names(ty)?;
                let mut loads = Vec::new();
                let mut stores = Vec::new();
                for (i, m) in members.iter().enumerate() {
                    let Some(off) = self.member_deco0(ty, i, Decoration::Offset) else { return fail("a member of a raw block needs an Offset") };
                    let q = RawPtr {
                        ms: self.member_deco0(ty, i, Decoration::MatrixStride).map(i64::from),
                        rm: self.member_deco(ty, i, Decoration::RowMajor).is_some(),
                        cstride: None,
                        ..base.plus(i64::from(off))
                    };
                    if store {
                        self.raw_store(&q, *m, &format!("v.{}", fns[i]), &mut stores)?;
                    } else {
                        loads.push(self.raw_load(&q, *m)?);
                    }
                }
                if store {
                    format!("fn {name}(o: {oty}, v: {nat}) {{\n  {}\n}}", stores.join("\n  "))
                } else {
                    format!("fn {name}(o: {oty}) -> {nat} {{\n  return {nat}({});\n}}", loads.join(", "))
                }
            }
            _ => return fail("internal: no raw helper for the type"),
        };
        self.struct_defs.push(body);
        Ok(name)
    }

    // ===========================================================================
    // Pointers

    /// The pointer to the element `idx` of the aggregate `p` points to (`elem_type` is the element's type).
    pub(crate) fn raw_step(&mut self, p: &Ptr, idx: &Idx, elem_type: u32) -> R<Ptr> {
        let Some(rp) = p.raw.as_deref() else { return fail("internal: raw pointer without a location") };
        let child = match self.t(p.ty)? {
            SType::Struct { .. } => {
                let Some(c) = idx.c else { return fail("struct member index must be constant") };
                let c = c.max(0) as usize;
                let Some(off) = self.member_deco0(p.ty, c, Decoration::Offset) else { return fail("a member of a raw block needs an Offset") };
                let mut q = rp.plus(i64::from(off));
                q.ms = self.member_deco0(p.ty, c, Decoration::MatrixStride).map(i64::from);
                q.rm = self.member_deco(p.ty, c, Decoration::RowMajor).is_some();
                q.cstride = None;
                q
            }
            SType::Array { .. } | SType::RuntimeArray { .. } => {
                let Some(stride) = self.deco0(p.ty, Decoration::ArrayStride) else { return fail("an array in a raw block needs an ArrayStride") };
                rp.plus_idx(idx, i64::from(stride))
            }
            SType::Vector { comp, .. } => {
                let (bytes, _) = self.scalar_info(comp)?;
                let mut q = rp.plus_idx(idx, rp.cstride.unwrap_or(bytes));
                q.cstride = None;
                q
            }
            SType::Matrix { col, .. } => {
                let SType::Vector { comp, n: rows } = self.t(col)? else { return fail("internal: matrix of non-vectors") };
                let (cs, _) = self.scalar_info(comp)?;
                let ms = rp.ms.unwrap_or_else(|| natural_matrix_stride(rows, cs));
                if rp.rm {
                    let mut q = rp.plus_idx(idx, cs);
                    q.cstride = Some(ms);
                    q
                } else {
                    let mut q = rp.plus_idx(idx, ms);
                    q.cstride = None;
                    q
                }
            }
            _ => return fail("invalid access chain"),
        };
        let mut q = Ptr::new(PKind::Raw, "", rep_nat(), elem_type);
        q.raw = Some(Box::new(child));
        q.readonly = p.readonly;
        q.block = p.block.clone();
        q.image = p.image.clone();
        Ok(q)
    }

    pub(crate) fn raw_ptr_load(&mut self, p: &Ptr) -> R<String> {
        let Some(rp) = p.raw.as_deref() else { return fail("internal: raw pointer without a location") };
        let rp = rp.clone();
        // (A read of an element of a raw access chain that ends past the descriptor's range gives zeros.)
        let Some(inside) = rp.element_in_range() else { return self.raw_load(&rp, p.ty) };
        // (WGSL has no `select` of arrays, which the vectors of 64-bit components are: each component is selected.)
        if let SType::Vector { comp, n } = self.t(p.ty)? {
            if self.wt(p.ty)?.starts_with("array<") {
                let (bytes, _) = self.scalar_info(comp)?;
                let step = rp.cstride.unwrap_or(bytes);
                let zero = self.raw_scalar_wgsl_type(comp)?;
                let mut parts = Vec::new();
                for k in 0..n {
                    parts.push(format!("select({zero}(), {}, {inside})", self.raw_scalar_load(&rp.plus(k * step), comp)?));
                }
                return Ok(format!("{}({})", self.wt(p.ty)?, parts.join(", ")));
            }
        }
        let v = self.raw_load(&rp, p.ty)?;
        Ok(format!("select({}(), {v}, {inside})", self.wt(p.ty)?))
    }

    pub(crate) fn raw_ptr_store(&mut self, p: &Ptr, v: &str) -> R<Vec<String>> {
        let Some(rp) = p.raw.as_deref() else { return fail("internal: raw pointer without a location") };
        let rp = rp.clone();
        if rp.var == super::varptr::VPD {
            self.vp_mark_written();
        }
        if rp.var == super::varptr::BDA {
            self.bda_writes = true;
        }
        let mut out = Vec::new();
        let Some(inside) = rp.element_in_range() else {
            self.raw_store(&rp, p.ty, v, &mut out)?;
            return Ok(out);
        };
        // (A write to an element of a raw access chain that ends past the descriptor's range does nothing.)
        out.push(format!("if ({inside}) {{"));
        self.raw_store(&rp, p.ty, v, &mut out)?;
        out.push("}".to_string());
        Ok(out)
    }

    /// `OpArrayLength` of the runtime array member `member` of the raw block struct `p` points to, as a `u32`.
    pub(crate) fn raw_array_length(&mut self, p: &Ptr, member: u32) -> R<String> {
        self.raw_array_length_of(p, member, false)
    }

    /// [`SpirvFrontend::raw_array_length`] for a 64-bit result (a `vec2<u32>`, `x` the low word): a block of more than 4 GiB may have
    /// more than 2^32 elements.
    pub(crate) fn raw_array_length64(&mut self, p: &Ptr, member: u32) -> R<String> {
        self.raw_array_length_of(p, member, true)
    }

    fn raw_array_length_of(&mut self, p: &Ptr, member: u32, wide_result: bool) -> R<String> {
        let Some(rp) = p.raw.as_deref() else { return fail("internal: raw pointer without a location") };
        let SType::Struct { members } = self.t(p.ty)? else { return fail("OpArrayLength needs a structure") };
        let Some(m) = members.get(member as usize).copied() else { return fail("OpArrayLength: no such member") };
        let off = self.member_deco0(p.ty, member as usize, Decoration::Offset).map(i64::from).unwrap_or(0);
        let Some(stride) = self.deco0(m, Decoration::ArrayStride).map(i64::from) else { return fail("an array in a raw block needs an ArrayStride") };
        let base = rp.plus(off);
        // A buffer of a descriptor heap: the range its descriptor says, from the start of the buffer.
        if let Some((start, range)) = &rp.extent {
            let at = format!("({} - {start})", base.off);
            let n = format!("((max({range}, {at}) - {at}) / {stride}u)");
            return Ok(if wide_result { format!("vec2<u32>({n}, 0u)") } else { n });
        }
        // (A robust block's words are the descriptor's range, not the binding's.)
        let words = if self.features.robust_buffers { format!("{}_n()", rp.var) } else { format!("arrayLength(&{})", rp.var) };
        // (The byte count of a range of 4 GiB or more, the location and the division are 64-bit: a robust block's range may be that large
        // even with 32-bit offsets, and its words still fit their count.)
        let f = if wide_result { "_wp_arrlen64" } else { "_wp_arrlen" };
        if self.features.wide_indexing {
            return Ok(format!("{f}({words}, {}, {stride}u)", base.wide_expr()));
        }
        if !self.features.robust_buffers {
            // (A binding's words are at most what a WebGPU binding holds: below 4 GiB of bytes.)
            let n = format!("((max({words} * 4u, {}) - {}) / {stride}u)", base.off, base.off);
            return Ok(if wide_result { format!("vec2<u32>({n}, 0u)") } else { n });
        }
        self.tr.helper_defs.entry("_wp_helpers".to_string()).or_insert_with(|| WIDE_HELPERS.to_string());
        Ok(format!("{f}({words}, vec2<u32>({}, 0u), {stride}u)", base.off))
    }

    // ===========================================================================
    // Atomics

    /// `name(location, operands...)` on the word `word` of the raw block `var` (an array of atomic words), or through the
    /// dispatching wrapper of the pointers selected at run time (`dynp`) or the device address space (`device`).
    pub(crate) fn raw_atomic_call(&mut self, var: &str, dynp: bool, device: bool, word: &str, name: &'static str, extra: &[String]) -> String {
        let args: String = extra.iter().map(|e| format!(", {e}")).collect();
        if dynp {
            self.vp_atomics.insert(name, super::varptr::VpAtomic { args: extra.len() as u8 });
            format!("{}_{name}({word}{args})", super::varptr::VPD)
        } else if device {
            // (The embedder declares the device address space's wrappers, which return a compare-exchange as a vec2.)
            format!("{}_{name}({word}{args})", super::varptr::BDA)
        } else if self.features.robust_buffers && !self.wg_raw_names.iter().any(|n| n == var) {
            // The embedder's wrapper checks the range (a robust block's variable is not an array of its own words).
            format!("{var}_{name}({word}{args})")
        } else {
            format!("{name}(&{var}[{word}]{args})")
        }
    }

    /// OpAtomic* on an integer or float of a raw block (the block's variable is an array of atomic words).
    pub(crate) fn emit_raw_atomic(&mut self, ins: &Instruction, p: &Ptr) -> R<()> {
        let w = &ins.w;
        let op = ins.op;
        let Some(rp) = p.raw.as_deref().cloned() else { return fail("internal: raw pointer without a location") };
        if p.readonly || p.block.as_ref().is_some_and(|b| b.borrow().kind == BlockKind::Ubo) {
            return fail("atomic operation on a read-only block");
        }
        // (Two or four half floats are one or two words: `SPV_NV_shader_atomic_fp16_vector`.)
        let lanes = self.half_vector_lanes(p.ty);
        let (bytes, sc) = if lanes.is_some() { (2 * lanes.unwrap_or(0), Sc::Float) } else { self.scalar_info(p.ty)? };
        if bytes != 4 && bytes != 8 && !(bytes == 2 && sc == Sc::Float) {
            return fail("atomic operations require a 32 or 64-bit integer or float, or a 16-bit float");
        }
        if let Some(b) = &p.block {
            b.borrow_mut().written = true;
        }
        let dynp = rp.var == super::varptr::VPD;
        let device = rp.var == super::varptr::BDA;
        if dynp {
            self.vp_mark_written();
        }
        if device && op != Op::AtomicLoad {
            self.bda_writes = true;
        }
        if bytes == 8 {
            // Memory of the workgroup (a variable that is not a block, reached by no device address or pointer selected at run time)
            // takes the lock of the workgroup; the rest the lock of the device.
            let lock = self.lock64(dynp || device || p.block.is_some());
            let base = rp.word(0);
            let at = |this: &mut Self, i: usize, name: &'static str, extra: &[String], dep: &str| -> String {
                this.raw_atomic_call(&rp.var, dynp, device, &format!("({base} + {i}u + {dep})"), name, extra)
            };
            // (The word of the location is its address in the words of its block, or in those of the device; a pointer selected at run time
            // has no address of its own.)
            let key = if dynp { None } else { Some((if device { "bda".to_string() } else { format!("{}{}", super::calls_atomics::RAW_SPACE, rp.var) }, rp.word(0))) };
            return self.emit_atomic64(ins, lock, key, None, &at);
        }
        let word = rp.word(0);
        // A half float is 16 bits of the word at its offset (the upper half when bit 1 of the byte offset is set).
        let shift = if bytes == 2 && lanes.is_none() { Some(format!("(({}) & 2u) << 3u", rp.off)) } else { None };
        // `name(location, operands...)` on the block's atomic words, or through the dispatching wrapper.
        let at = |this: &mut Self, name: &'static str, extra: &[String]| -> String {
            let (name, extra, take) = super::calls_atomics::fence_atomic(this.tr.layout.fence, name, extra, false);
            let call = this.raw_atomic_call(&rp.var, dynp, device, &word, name, &extra);
            take.map_or(call.clone(), |t| format!("{t}({call})"))
        };
        if let Some(shift) = shift {
            return self.emit_half_atomic(ins, &shift, dynp || device, &at);
        }
        if lanes == Some(2) {
            return self.emit_half2_atomic(ins, dynp || device, None, &at);
        }
        if sc == Sc::Float {
            return self.emit_float_atomic(ins, dynp || device, &at);
        }
        let u = |this: &mut Self, i: usize| this.as_kind(w[i], ScalarKind::Uint);
        if op == Op::AtomicStore {
            let v = u(self, 3)?;
            let c = at(self, "atomicStore", &[v]);
            self.emit(&format!("{c};"));
            return Ok(());
        }
        let (rt, id) = (w[0], w[1]);
        let code: String = match op {
            Op::AtomicLoad => at(self, "atomicLoad", &[]),
            Op::AtomicExchange => { let v = u(self, 5)?; at(self, "atomicExchange", &[v]) }
            Op::AtomicIIncrement => at(self, "atomicAdd", &["1u".to_string()]),
            Op::AtomicIDecrement => at(self, "atomicSub", &["1u".to_string()]),
            Op::AtomicIAdd => { let v = u(self, 5)?; at(self, "atomicAdd", &[v]) }
            Op::AtomicISub => { let v = u(self, 5)?; at(self, "atomicSub", &[v]) }
            Op::AtomicUMin => { let v = u(self, 5)?; at(self, "atomicMin", &[v]) }
            Op::AtomicUMax => { let v = u(self, 5)?; at(self, "atomicMax", &[v]) }
            Op::AtomicAnd => { let v = u(self, 5)?; at(self, "atomicAnd", &[v]) }
            Op::AtomicOr => { let v = u(self, 5)?; at(self, "atomicOr", &[v]) }
            Op::AtomicXor => { let v = u(self, 5)?; at(self, "atomicXor", &[v]) }
            Op::AtomicSMin | Op::AtomicSMax => {
                // Signed order over the unsigned words: a compare-exchange loop.
                let (old, val, r) = (self.tr.fresh("am"), self.tr.fresh("am"), self.tr.fresh("am"));
                let v = u(self, 5)?;
                let f = if op == Op::AtomicSMin { "min" } else { "max" };
                self.emit(&format!("let {val} = {v};"));
                let load = at(self, "atomicLoad", &[]);
                self.emit(&format!("var {old} = {load};"));
                self.emit("loop {");
                self.helper_exit()?;
                let cas = at(self, "atomicCompareExchangeWeak", &[old.clone(), format!("bitcast<u32>({f}(bitcast<i32>({old}), bitcast<i32>({val})))")]);
                self.emit(&format!("  let {r} = {cas};"));
                let (ex, prev) = if dynp || device { (format!("{r}.y == 1u"), format!("{r}.x")) } else { (format!("{r}.exchanged"), format!("{r}.old_value")) };
                self.emit(&format!("  if ({ex}) {{ break; }}"));
                self.emit(&format!("  {old} = {prev};"));
                self.emit("}");
                old
            }
            Op::AtomicCompareExchange | Op::AtomicCompareExchangeWeak => {
                let tmp = self.tr.fresh("cas");
                let r = self.tr.fresh("cas");
                let cmpv = self.tr.fresh("cas");
                self.emit(&format!("var {tmp}: u32;"));
                let v7 = u(self, 7)?;
                self.emit(&format!("let {cmpv} = {v7};"));
                self.emit("loop {");
                self.helper_exit()?;
                let v6 = u(self, 6)?;
                let cas = at(self, "atomicCompareExchangeWeak", &[cmpv.clone(), v6]);
                self.emit(&format!("  let {r} = {cas};"));
                let (ex, prev) = if dynp || device { (format!("{r}.y == 1u"), format!("{r}.x")) } else { (format!("{r}.exchanged"), format!("{r}.old_value")) };
                self.emit(&format!("  if ({ex} || {prev} != {cmpv}) {{ {tmp} = {prev}; break; }}"));
                self.emit("}");
                tmp
            }
            _ => return fail("unsupported atomic"),
        };
        let c = self.to_result(&code, ScalarKind::Uint, rt)?;
        self.def(id, rt, &c)
    }
}
