//! Uniform values: the `glUniform*` setters.
//!
//! Ports `src/gl/programs/uniforms.ts`. Values are written into the CPU copy of the program's default uniform block
//! (`Program::uniform_data`) at the offsets / strides the linker computed, and `uniform_version` is bumped. Sampler
//! and image uniforms set the unit of the layout's sampler / image record instead.
//!
//! The location -> (uniform, array element) table is `ProgramLayout::locations` (TS `layout.locations`); the name ->
//! location table of `interface.ts` is `Program::uniform_location_names`, built at link.

use std::rc::Rc;

use gl_shader::consteval::{half_bits, half_value};
use gl_shader::linker::{ProgramLayout, UniformInfo};
use gl_shader::types::{scalar_kind, GType, ScalarKind};

use super::Program;
use crate::share::ShareTables;
use crate::textures::{MAX_IMAGE_UNITS, MAX_TEXTURE_UNITS};
use crate::{Context, GlError, GlResult};

/// The values of a `glUniform*` call: the element type is the C type of the entry point (`f`, `i`, `ui`, `d`, `i64`,
/// `ui64`).
#[derive(Clone, Copy, Debug)]
pub enum UniformValues<'a> {
    F32(&'a [f32]),
    I32(&'a [i32]),
    U32(&'a [u32]),
    F64(&'a [f64]),
    I64(&'a [i64]),
    U64(&'a [u64]),
}

#[derive(Clone, Copy)]
pub(crate) struct UniformPatch {
    pub offset: i64,
    pub bytes: [u8; 16],
    pub len: usize,
}

/// The base type letter of TS `setUniform` (`'f' | 'i' | 'u' | 'd' | 'l' | 'L'`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Base {
    F,
    I,
    U,
    D,
    /// 64-bit signed.
    L,
    /// 64-bit unsigned.
    UL,
}

impl UniformValues<'_> {
    pub fn len(&self) -> usize {
        match self {
            UniformValues::F32(v) => v.len(),
            UniformValues::I32(v) => v.len(),
            UniformValues::U32(v) => v.len(),
            UniformValues::F64(v) => v.len(),
            UniformValues::I64(v) => v.len(),
            UniformValues::U64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn base(&self) -> Base {
        match self {
            UniformValues::F32(_) => Base::F,
            UniformValues::I32(_) => Base::I,
            UniformValues::U32(_) => Base::U,
            UniformValues::F64(_) => Base::D,
            UniformValues::I64(_) => Base::L,
            UniformValues::U64(_) => Base::UL,
        }
    }

    /// Element `i` as a JS number (the 64-bit integers are exact only below 2^53, as `Number(bigint)`).
    fn num(&self, i: usize) -> f64 {
        match self {
            UniformValues::F32(v) => f64::from(v[i]),
            UniformValues::I32(v) => f64::from(v[i]),
            UniformValues::U32(v) => f64::from(v[i]),
            UniformValues::F64(v) => v[i],
            UniformValues::I64(v) => v[i] as f64,
            UniformValues::U64(v) => v[i] as f64,
        }
    }

    /// Element `i` as 64 bits (`BigInt.asUintN(64, ..)`).
    fn bits64(&self, i: usize) -> u64 {
        match self {
            UniformValues::I64(v) => v[i] as u64,
            UniformValues::U64(v) => v[i],
            // `BigInt(Math.trunc(x))` of a number.
            _ => {
                let x = self.num(i).trunc();
                (x as i128) as u64
            }
        }
    }

    /// JS truthiness (`v ? 1 : 0`).
    fn truthy(&self, i: usize) -> bool {
        match self {
            UniformValues::I64(v) => v[i] != 0,
            UniformValues::U64(v) => v[i] != 0,
            _ => {
                let x = self.num(i);
                x != 0.0 && !x.is_nan()
            }
        }
    }
}

/// Writes `bytes` at `off` of the uniform data (out of range writes are dropped: a JS `DataView` would throw).
pub(crate) fn put(buf: &mut [u8], off: i64, bytes: &[u8]) {
    let Ok(off) = usize::try_from(off) else { return };
    if let Some(d) = buf.get_mut(off..off + bytes.len()) {
        d.copy_from_slice(bytes);
    }
}

/// The `N` bytes at `off` of the uniform data (zeros when out of range).
pub(crate) fn get<const N: usize>(buf: &[u8], off: i64) -> [u8; N] {
    let mut out = [0u8; N];
    if let Ok(off) = usize::try_from(off) {
        if let Some(s) = buf.get(off..off + N) {
            out.copy_from_slice(s);
        }
    }
    out
}

/// Byte offset of array element `element` of uniform `u` in the default block (`u.offset + element * stride`).
pub(crate) fn element_offset(u: &UniformInfo, element: i64) -> i64 {
    u.offset + element * if u.size > 1 { u.array_stride } else { 0 }
}

impl Program {
    /// The linked layout for modification (`Rc::make_mut`: copies the layout when another holder shares it).
    pub(crate) fn layout_mut(&mut self) -> Option<&mut ProgramLayout> {
        self.layout.as_mut().map(|l| Rc::make_mut(&mut **l))
    }
}

/// What a uniform location refers to: the uniform and the array element (cloned out of the layout).
pub(crate) struct Located<'a> {
    pub u: &'a UniformInfo,
    pub element: i64,
}

/// TS `setUniform` / `setUniformMatrix` prologue: the linked program, the location and the count rules. `Ok(None)`:
/// the call is ignored without an error.
fn locate<'a>(layout: Option<&'a ProgramLayout>, linked: bool, location: i32, func: &str) -> GlResult<Option<Located<'a>>> {
    if location == -1 {
        return Ok(None);
    }
    let Some(layout) = layout.filter(|_| linked) else {
        return Err(GlError::invalid_operation(format!("{func}: program not linked")));
    };
    let li = usize::try_from(location).ok().and_then(|l| layout.locations.get(l).copied().flatten());
    let Some(li) = li else {
        // ARB_explicit_uniform_location: the explicit location of an inactive uniform is ignored without an error.
        if layout.inactive_locations.as_ref().is_some_and(|s| s.contains(&i64::from(location))) {
            return Ok(None);
        }
        return Err(GlError::invalid_operation(format!("{func}: invalid location {location}")));
    };
    let u = layout.uniforms.get(li.uniform as usize).ok_or_else(|| GlError::invalid_operation(format!("{func}: invalid location {location}")))?;
    Ok(Some(Located { u, element: li.element }))
}

/// "count > 1 for a non-array uniform" (an array trimmed to one active element, "a[0]" with size 1, is still an array).
fn check_count(u: &UniformInfo, count: i32, func: &str) -> GlResult<()> {
    if count > 1 && u.size == 1 && !u.name.ends_with(']') {
        return Err(GlError::invalid_operation(format!("{func}: count > 1 for a non-array uniform")));
    }
    Ok(())
}

/// TS `setUniform` for program `name` (see [`Context::set_uniform`]).
pub(crate) fn set_uniform_in(t: &mut ShareTables, name: u32, location: i32, count: i32, values: UniformValues, comps: usize, func: &str) -> GlResult<()> {
    let Some(p) = t.program_opt_mut(name) else { return Ok(()) };
    let layout = p.layout.as_ref().map(|l| &***l);
    let Some(Located { u, element }) = locate(layout, p.link_status, location, func)? else { return Ok(()) };
    if count < 0 {
        return Err(GlError::invalid_value(format!("{func}: negative count")));
    }
    check_count(&u, count, func)?;
    let n = i64::from(count).min(u.size - element).max(0) as usize;
    let base = values.base();
    let ty = &u.ty;
    if let GType::Sampler(_) | GType::Image(_) = ty {
        let bindless = match ty {
            GType::Sampler(s) => s.bh,
            GType::Image(i) => i.bh,
            _ => false,
        };
        if base != Base::I || comps != 1 {
            return Err(GlError::invalid_operation(format!("{func}: samplers must be set with glUniform1i(v)")));
        }
        let UniformValues::I32(vals) = values else { return Ok(()) };
        if vals.len() < n {
            return Err(GlError::invalid_value(format!("{func}: not enough values")));
        }
        if bindless {
            // ARB_bindless_texture: a bindless sampler / image uniform set with glUniform1i holds a texture / image unit.
            for (k, v) in vals.iter().take(n).enumerate() {
                let off = element_offset(&u, element + k as i64);
                put(&mut p.uniform_data, off, &(*v as u32).to_le_bytes());
                put(&mut p.uniform_data, off + 4, &0u32.to_le_bytes());
            }
            p.uniform_version += 1;
            p.resource_version += 1;
            return Ok(());
        }
        let is_sampler = matches!(ty, GType::Sampler(_));
        // Units out of range are INVALID_VALUE and change nothing (GL 4.6 section 7.6.1).
        let max_units = (if is_sampler { MAX_TEXTURE_UNITS } else { MAX_IMAGE_UNITS }) as i64;
        for v in vals.iter().take(n) {
            if i64::from(*v) < 0 || i64::from(*v) >= max_units {
                return Err(GlError::invalid_value(format!("{func}: invalid {} unit {v}", if is_sampler { "texture" } else { "image" })));
            }
        }
        let first = if is_sampler { u.sampler_index } else { u.image_index };
        let Some(layout) = p.layout_mut() else { return Ok(()) };
        let mut changed = false;
        for (k, v) in vals.iter().take(n).enumerate() {
            let Some(idx) = first.map(|f| f + element + k as i64).and_then(|i| usize::try_from(i).ok()) else { continue };
            if is_sampler {
                if let Some(s) = layout.samplers.get_mut(idx) {
                    changed |= s.unit != i64::from(*v);
                    s.unit = i64::from(*v);
                }
            } else if let Some(im) = layout.images.get_mut(idx) {
                changed |= im.unit != i64::from(*v);
                im.unit = i64::from(*v);
            }
        }
        if changed {
            p.resource_version += 1;
        }
        return Ok(());
    }
    let sk = scalar_kind(ty);
    let tc = match ty {
        GType::Vector(_, n) => *n as usize,
        GType::Scalar(_) => 1,
        _ => 0,
    };
    let mismatch = || GlError::invalid_operation(format!("{func}: type mismatch for uniform '{}'", u.name));
    let Some(sk) = sk.filter(|_| !matches!(ty, GType::Matrix(_)) && tc == comps) else { return Err(mismatch()) };
    // bool uniforms accept glUniform*f/i/ui (GL 4.6 §7.6.1), not glUniform*d.
    let ok = match sk {
        ScalarKind::Bool => !matches!(base, Base::D | Base::L | Base::UL),
        ScalarKind::Float | ScalarKind::Float16 => base == Base::F,
        ScalarKind::Double => base == Base::D,
        ScalarKind::Int => base == Base::I,
        ScalarKind::Uint => base == Base::U,
        ScalarKind::Int64 => base == Base::L,
        ScalarKind::Uint64 => base == Base::UL,
    };
    if !ok {
        return Err(mismatch());
    }
    if values.len() < n * comps {
        return Err(GlError::invalid_value(format!("{func}: not enough values")));
    }
    for k in 0..n {
        let off = element_offset(&u, element + k as i64);
        for c in 0..comps {
            let i = k * comps + c;
            let o = off + c as i64 * if matches!(sk, ScalarKind::Double | ScalarKind::Int64 | ScalarKind::Uint64) { 8 } else if sk == ScalarKind::Float16 && !u.half_as_float { 2 } else { 4 };
            let buf = &mut p.uniform_data;
            match sk {
                // (Emulated half floats are stored as floats holding the rounded value.)
                ScalarKind::Float16 if u.half_as_float => put(buf, o, &(half_value(half_bits(values.num(i))) as f32).to_le_bytes()),
                ScalarKind::Float16 => put(buf, o, &(half_bits(values.num(i)) as u16).to_le_bytes()),
                ScalarKind::Int64 | ScalarKind::Uint64 => put(buf, o, &values.bits64(i).to_le_bytes()),
                ScalarKind::Double => put(buf, o, &values.num(i).to_le_bytes()),
                ScalarKind::Float => put(buf, o, &(values.num(i) as f32).to_le_bytes()),
                ScalarKind::Bool => put(buf, o, &u32::from(values.truthy(i)).to_le_bytes()),
                ScalarKind::Uint => put(buf, o, &(values.num(i) as u32).to_le_bytes()),
                ScalarKind::Int => put(buf, o, &(values.num(i) as i32).to_le_bytes()),
            }
        }
    }
    p.uniform_version += 1;
    Ok(())
}

/// Fast implementation for `glUniform4f`; `None` means the type needs the general conversion path.
fn set_uniform_f32x4_in(t: &mut ShareTables, name: u32, location: i32, values: [f32; 4], func: &str, capture_patch: bool) -> Option<GlResult<Option<UniformPatch>>> {
    let Some(p) = t.program_opt_mut(name) else { return Some(Ok(None)) };
    let layout = p.layout.as_ref().map(|l| &***l);
    let Located { u, element } = match locate(layout, p.link_status, location, func) {
        Ok(Some(located)) => located,
        Ok(None) => return Some(Ok(None)),
        Err(e) => return Some(Err(e)),
    };
    let GType::Vector(kind, 4) = u.ty else { return None };
    let width = match kind {
        ScalarKind::Float | ScalarKind::Bool => 4,
        ScalarKind::Float16 if u.half_as_float => 4,
        ScalarKind::Float16 => 2,
        _ => return None,
    };
    let offset = element_offset(u, element);
    let half_as_float = u.half_as_float;
    let mut patch = capture_patch.then_some(UniformPatch { offset, bytes: [0; 16], len: 4 * width });
    for (i, value) in values.into_iter().enumerate() {
        let at = offset + (i * width) as i64;
        let mut encoded = [0u8; 4];
        match kind {
            ScalarKind::Float => encoded = value.to_le_bytes(),
            ScalarKind::Bool => encoded = u32::from(value != 0.0 && !value.is_nan()).to_le_bytes(),
            ScalarKind::Float16 if half_as_float => {
                let rounded = half_value(half_bits(f64::from(value))) as f32;
                encoded = rounded.to_le_bytes();
            }
            ScalarKind::Float16 => encoded[..2].copy_from_slice(&half_bits(f64::from(value)).to_le_bytes()),
            _ => unreachable!(),
        }
        if let Some(patch) = patch.as_mut() {
            let patch_at = i * width;
            patch.bytes[patch_at..patch_at + width].copy_from_slice(&encoded[..width]);
        }
        put(&mut p.uniform_data, at, &encoded[..width]);
    }
    p.uniform_version += 1;
    Some(Ok(patch))
}

/// TS `setUniformMatrix` for program `name` (see [`Context::set_uniform_matrix`]).
pub(crate) fn set_uniform_matrix_in(t: &mut ShareTables, name: u32, location: i32, count: i32, transpose: bool, cols: usize, rows: usize, values: UniformValues, func: &str) -> GlResult<()> {
    let Some(p) = t.program_opt_mut(name) else { return Ok(()) };
    let layout = p.layout.as_ref().map(|l| &***l);
    let Some(Located { u, element }) = locate(layout, p.link_status, location, func)? else { return Ok(()) };
    if count < 0 {
        return Err(GlError::invalid_value(format!("{func}: negative count")));
    }
    let dbl = matches!(values, UniformValues::F64(_));
    match &u.ty {
        GType::Matrix(m) if m.c as usize == cols && m.r as usize == rows && m.d == dbl => {}
        _ => return Err(GlError::invalid_operation(format!("{func}: type mismatch for uniform '{}'", u.name))),
    }
    check_count(&u, count, func)?;
    let n = i64::from(count).min(u.size - element).max(0) as usize;
    if values.len() < n * cols * rows {
        return Err(GlError::invalid_value(format!("{func}: not enough values")));
    }
    for k in 0..n {
        let off = element_offset(&u, element + k as i64);
        let base = k * cols * rows;
        for c in 0..cols {
            for r in 0..rows {
                let i = if transpose { base + r * cols + c } else { base + c * rows + r };
                let at = off + c as i64 * u.matrix_stride + r as i64 * if dbl { 8 } else { 4 };
                if dbl {
                    put(&mut p.uniform_data, at, &values.num(i).to_le_bytes());
                } else {
                    put(&mut p.uniform_data, at, &(values.num(i) as f32).to_le_bytes());
                }
            }
        }
    }
    p.uniform_version += 1;
    Ok(())
}

impl Context {
    /// Tracks whether every default-uniform write since the preserved draw was a scalar vec4 update.
    fn mark_single_plan_uniforms_dirty(&mut self, simple: bool) {
        if self.draw.single_plan.is_none() {
            return;
        }
        if !self.draw.single_plan_uniforms_dirty {
            self.draw.single_plan_uniforms_simple = simple;
        } else {
            self.draw.single_plan_uniforms_simple &= simple;
        }
        self.draw.single_plan_uniforms_dirty = true;
    }

    /// TS `uniformTarget`: the program targeted by glUniform*: the current program, or the pipeline's active
    /// program. INVALID_OPERATION without one.
    pub fn uniform_target(&mut self, func: &str) -> GlResult<u32> {
        let name = match self.programs.current_program {
            0 => self.programs.current_pipeline_ref().map_or(0, |pp| pp.active_program),
            p => p,
        };
        match name {
            0 => Err(GlError::invalid_operation(format!("{func}: no current program"))),
            p => Ok(p),
        }
    }

    /// TS `setUniform` on program `program`: `comps` components per element, `count` elements. Port of the type rules
    /// of GL 4.6 section 7.6.1: INVALID_OPERATION for a type / size mismatch or an unlinked program, location -1 is
    /// ignored.
    pub fn set_uniform(&mut self, program: u32, location: i32, count: i32, values: UniformValues, comps: usize, func: &str) -> GlResult<()> {
        if location == -1 {
            return Ok(());
        }
        self.mark_single_plan_uniforms_dirty(false);
        let share = self.share_ref();
        let mut t = share.lock();
        // EXT_mesh_shader: a mesh program's uniform is set in each internal program that has it.
        if location != -1 {
            if let Some(route) = crate::mesh::programs::route_in(&t, program, location) {
                let Some((targets, element)) = route else {
                    return Err(GlError::invalid_operation(format!("{func}: invalid location {location}")));
                };
                for (prog, loc) in targets {
                    set_uniform_in(&mut t, prog, (loc + element) as i32, count, values, comps, func)?;
                }
                return Ok(());
            }
        }
        set_uniform_in(&mut t, program, location, count, values, comps, func)
    }

    /// TS `setUniformMatrix`: `cols` x `rows` matrices (double precision when `values` are `F64`).
    pub fn set_uniform_matrix(&mut self, program: u32, location: i32, count: i32, transpose: bool, cols: usize, rows: usize, values: UniformValues, func: &str) -> GlResult<()> {
        if location == -1 {
            return Ok(());
        }
        self.mark_single_plan_uniforms_dirty(false);
        let share = self.share_ref();
        let mut t = share.lock();
        // EXT_mesh_shader: a mesh program's uniform is set in each internal program that has it.
        if location != -1 {
            if let Some(route) = crate::mesh::programs::route_in(&t, program, location) {
                let Some((targets, element)) = route else {
                    return Err(GlError::invalid_operation(format!("{func}: invalid location {location}")));
                };
                for (prog, loc) in targets {
                    set_uniform_matrix_in(&mut t, prog, (loc + element) as i32, count, transpose, cols, rows, values, func)?;
                }
                return Ok(());
            }
        }
        set_uniform_matrix_in(&mut t, program, location, count, transpose, cols, rows, values, func)
    }

    /// `glUniform{1,2,3,4}{f,i,ui,d}{,v}` (and the 64-bit forms): [`Self::uniform_target`] then [`Self::set_uniform`].
    pub fn uniform(&mut self, location: i32, count: i32, values: UniformValues, comps: usize, func: &str) -> GlResult<()> {
        let p = self.uniform_target(func)?;
        self.set_uniform(p, location, count, values, comps, func)
    }

    /// `glUniform4f` scalar-argument path; uncommon uniform types retain the complete generic validation path.
    pub fn uniform_f32x4(&mut self, location: i32, values: [f32; 4], func: &str) -> GlResult<()> {
        let program = self.uniform_target(func)?;
        if location == -1 {
            return Ok(());
        }
        let share = self.share_ref();
        let mut t = share.lock();
        if crate::mesh::programs::route_in(&t, program, location).is_some() {
            drop(t);
            self.mark_single_plan_uniforms_dirty(false);
            return self.set_uniform(program, location, 1, UniformValues::F32(&values), 4, func);
        }
        let capture_patch = self.single_plan_needs_uniform_patch(program);
        if let Some(r) = set_uniform_f32x4_in(&mut t, program, location, values, func, capture_patch) {
            match r {
                Ok(patch) => {
                    self.mark_single_plan_uniforms_dirty(true);
                    self.remember_single_plan_uniform_patch(&t, program, patch);
                    return Ok(());
                }
                Err(e) => {
                    self.mark_single_plan_uniforms_dirty(false);
                    return Err(e);
                }
            }
        }
        self.mark_single_plan_uniforms_dirty(false);
        set_uniform_in(&mut t, program, location, 1, UniformValues::F32(&values), 4, func)
    }

    /// `glUniformMatrix*{f,d}v`.
    pub fn uniform_matrix(&mut self, location: i32, count: i32, transpose: bool, cols: usize, rows: usize, values: UniformValues, func: &str) -> GlResult<()> {
        let p = self.uniform_target(func)?;
        self.set_uniform_matrix(p, location, count, transpose, cols, rows, values, func)
    }
}
