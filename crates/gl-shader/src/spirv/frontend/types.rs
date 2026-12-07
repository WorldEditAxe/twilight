//! Types: SPIR-V type queries, GLSL type mapping, constants. Ports `src/spirv/frontend/types.ts`.
use std::rc::Rc;

use crate::consteval::ConstScalar;
use crate::error::CompileError;
use crate::fp64::dconst;
use crate::int64::lconst;
use crate::names::is_wgsl_reserved;
use crate::spirv::spirv::Dim;
use crate::translator::stage_types::SpirvEnv;
use crate::translator::util::{float_literal, int_literal};
use crate::types::{vec, GType, ImageType, MatrixType, SampledKind, SamplerDim, SamplerType, ScalarKind, StructField, StructType};

use super::base::SpirvFrontend;
use super::ir::*;

/// Tint rejects an array constructor, and a `let` of a type, with more than 32767 scalar elements (and an array type of
/// 65536 items or more: "array count must be less than 65536").
const MAX_SCALARS: i64 = 32767;
/// The scalar elements of the chunks a constant array longer than that is declared in.
const CHUNK_SCALARS: i64 = 16384;

pub(crate) fn cval_truthy(v: &CVal) -> bool {
    match v {
        CVal::S(ConstScalar::Num(n)) => *n != 0.0 && !n.is_nan(),
        CVal::S(ConstScalar::Bool(b)) => *b,
        CVal::S(ConstScalar::Big(b)) => *b != 0,
        CVal::A(_) => true,
    }
}

/// JS `Number(v)`.
pub(crate) fn cval_number(v: &CVal) -> f64 {
    match v {
        CVal::S(ConstScalar::Num(n)) => *n,
        CVal::S(ConstScalar::Bool(b)) => *b as u8 as f64,
        CVal::S(ConstScalar::Big(b)) => *b as f64,
        CVal::A(_) => f64::NAN,
    }
}

impl SpirvFrontend {
    // ===========================================================================
    // Types

    pub(crate) fn t(&self, id: u32) -> R<SType> {
        if self.overflow.get() {
            return Err(stack_overflow());
        }
        match self.types.get(&id) {
            Some(t) => Ok(t.clone()),
            None if id == UNDEF => fail("unknown type id undefined"),
            None => fail(format!("unknown type id {id}")),
        }
    }

    /// Scalar kind of a scalar/vector/matrix type.
    pub(crate) fn scalar_kind_of(&self, id: u32) -> Option<ScalarKind> {
        if self.enter().is_err() {
            self.overflow.set(true);
            return None;
        }
        let r = self.scalar_kind_inner(id);
        self.leave();
        r
    }

    fn scalar_kind_inner(&self, id: u32) -> Option<ScalarKind> {
        match self.types.get(&id)? {
            SType::Bool => Some(ScalarKind::Bool),
            SType::Int { width, signed } => Some(if *width == 64 {
                if *signed { ScalarKind::Int64 } else { ScalarKind::Uint64 }
            } else if *signed {
                ScalarKind::Int
            } else {
                ScalarKind::Uint
            }),
            SType::Float { width } => Some(if *width == 64 { ScalarKind::Double } else { ScalarKind::Float }),
            SType::Vector { comp, .. } => self.scalar_kind_of(*comp),
            SType::Matrix { col, .. } => self.scalar_kind_of(*col),
            _ => None,
        }
    }

    pub(crate) fn comp_count(&self, id: u32) -> R<i64> {
        Ok(match self.t(id)? {
            SType::Vector { n, .. } => n,
            _ => 1,
        })
    }

    pub(crate) fn struct_name(&mut self, id: u32) -> String {
        if let Some(n) = self.struct_names.get(&id) {
            return n.clone();
        }
        let s = sanitize(self.names.get(&id).map(|s| s.as_str()));
        let n = format!("{}_{id}", if s.is_empty() { "S" } else { &s });
        self.struct_names.insert(id, n.clone());
        n
    }

    /// A structure without members: no bytes, so nothing is read or written for it.
    pub(crate) fn is_empty_struct(&self, ty: u32) -> bool {
        matches!(self.types.get(&ty), Some(SType::Struct { members }) if members.is_empty())
    }

    pub(crate) fn field_names(&mut self, id: u32) -> R<Vec<String>> {
        if let Some(r) = self.field_name_cache.get(&id) {
            return Ok(r.clone());
        }
        let SType::Struct { members } = self.t(id)? else { return Err(CompileError::internal("Cannot read properties of undefined (reading 'map')")) };
        let raw = self.member_names.get(&id).cloned().unwrap_or_default();
        let mut used = std::collections::HashSet::new();
        let mut r = Vec::new();
        for i in 0..members.len() {
            let s = sanitize(raw.get(i).and_then(|x| x.as_deref()));
            let mut n = if s.is_empty() { format!("m{i}") } else { s };
            if is_wgsl_reserved(&n) {
                n.push('_');
            }
            while used.contains(&n) {
                n.push('_');
            }
            used.insert(n.clone());
            r.push(n);
        }
        self.field_name_cache.insert(id, r.clone());
        Ok(r)
    }

    /// Natural WGSL spelling of a value type.
    pub(crate) fn wt(&mut self, id: u32) -> R<String> {
        self.enter()?;
        let r = self.wt_inner(id);
        self.leave();
        r
    }

    fn wt_inner(&mut self, id: u32) -> R<String> {
        if self.is_dyn_ptr_type(id) {
            return Ok("u32".into());
        }
        let t = self.t(id)?;
        match t {
            SType::Bool => Ok("bool".into()),
            SType::Int { width, signed } => Ok(if width == 64 { "vec2<u32>" } else if signed { "i32" } else { "u32" }.into()),
            SType::Float { width } => {
                // Half floats are the exactly equal `f32` (see `narrow.rs`).
                // Doubles: raw bits (vec2<u32>), dvecN an array of them, dmat an array of columns (GLSL path representation).
                Ok(if width == 64 { "vec2<u32>" } else { "f32" }.into())
            }
            SType::Vector { comp, n } => {
                if self.is64(comp) {
                    Ok(format!("array<vec2<u32>, {n}>"))
                } else {
                    Ok(format!("vec{n}<{}>", self.wt(comp)?))
                }
            }
            SType::Matrix { col, n } => {
                let SType::Vector { n: cn, .. } = self.t(col)? else { return Err(CompileError::internal("Cannot read properties of undefined (reading 'n')")) };
                if self.is_double(col) {
                    Ok(format!("array<array<vec2<u32>, {cn}>, {n}>"))
                } else {
                    Ok(format!("mat{n}x{cn}<f32>"))
                }
            }
            SType::Array { elem, len } => Ok(format!("array<{}, {len}>", self.wt(elem)?)),
            SType::RuntimeArray { elem } => Ok(format!("array<{}>", self.wt(elem)?)),
            // (A cooperative matrix is held whole by every invocation, row by row: see `coopmat.rs`.)
            SType::CoopMat { elem, rows, cols, .. } => Ok(format!("array<{}, {}>", self.wt(elem)?, rows * cols)),
            SType::Struct { members } => {
                let name = self.struct_name(id);
                if !self.struct_done.contains(&name) {
                    self.struct_done.insert(name.clone());
                    let fns = self.field_names(id)?;
                    let mut lines = Vec::new();
                    for (i, m) in members.iter().enumerate() {
                        lines.push(format!("  {}: {},", fns[i], self.wt(*m)?));
                    }
                    // (A WGSL structure has at least one member: the empty one holds a word nothing reads, as in the buffer layout.)
                    if members.is_empty() {
                        lines.push("  spvEmpty: u32,".into());
                    }
                    self.struct_defs.push(format!("struct {name} {{\n{}\n}}", lines.join("\n")));
                }
                Ok(name)
            }
            SType::Void => Ok(String::new()),
            o => fail(format!("type {} has no WGSL value type", o.k())),
        }
    }

    pub(crate) fn dim_of(&self, d: u32) -> R<SamplerDim> {
        Ok(match d {
            Dim::D1 => SamplerDim::D1,
            Dim::D2 => SamplerDim::D2,
            Dim::D3 => SamplerDim::D3,
            Dim::Cube => SamplerDim::Cube,
            Dim::Rect => SamplerDim::Rect,
            Dim::Buffer => SamplerDim::Buffer,
            // Vulkan environment: an input attachment is read like a 2D texture at the fragment's position.
            Dim::SubpassData | Dim::TileImageDataEXT if self.env == SpirvEnv::Vulkan => SamplerDim::D2,
            _ => return fail("subpass inputs are not supported"),
        })
    }

    pub(crate) fn image_scalar(&self, sampled: u32) -> SampledKind {
        match self.scalar_kind_of(sampled) {
            // (A 64-bit integer sampled type: the image is one of 64-bit integer texels, whose view's format is of two words.)
            Some(ScalarKind::Int | ScalarKind::Int64) => SampledKind::Int,
            Some(ScalarKind::Uint | ScalarKind::Uint64) => SampledKind::Uint,
            _ => SampledKind::Float,
        }
    }

    fn image_type_of(&self, image_id: u32) -> R<(u32, u32, u32, bool, bool, u32)> {
        match self.t(image_id)? {
            SType::Image { sampled, dim, depth, arrayed, ms, mode, .. } => Ok((sampled, dim, depth, arrayed, ms, mode)),
            _ => Err(CompileError::internal("Cannot read properties of undefined (reading 'dim')")),
        }
    }

    pub(crate) fn sampler_gtype(&self, image_id: u32) -> R<SamplerType> {
        let (sampled, dim, depth, arrayed, ms, _) = self.image_type_of(image_id)?;
        Ok(SamplerType { dim: self.dim_of(dim)?, arrayed, shadow: depth == 1, ms, s: self.image_scalar(sampled), bh: false })
    }

    pub(crate) fn image_gtype(&self, image_id: u32) -> R<ImageType> {
        let (sampled, dim, _, arrayed, ms, _) = self.image_type_of(image_id)?;
        // A storage image's texels are of its format's kind, whatever sampled type the image type declares (the
        // `SignExtend`/`ZeroExtend` operands convert between the two).
        let s = match self.t(image_id)? {
            SType::Image { format, mode: 2, .. } => match crate::spirv::spirv::image_format_name(format) {
                Some(n) if n.ends_with("ui") => SampledKind::Uint,
                Some(n) if n.ends_with('i') => SampledKind::Int,
                Some(_) => SampledKind::Float,
                None => self.image_scalar(sampled),
            },
            _ => self.image_scalar(sampled),
        };
        Ok(ImageType { dim: self.dim_of(dim)?, arrayed, ms, s, bh: false })
    }

    /// Whether `t` (an image type, or arrays of them) is a 64-bit integer storage image: `R64ui` or `R64i`, or one without a format
    /// whose sampled type is a 64-bit integer (the bound view's format is one of two 32-bit words). Its texels are the two words
    /// of the 32-bit two channel format of the texture, the low one first (see `emit_image`).
    pub(crate) fn wide_image(&self, t: u32) -> bool {
        self.wide_image_format(t).is_some()
    }

    /// [`Self::wide_image`] with whether the image is declared without a format (`Some(true)`), the one that reads what its bound
    /// view's format gives past the first two channels.
    pub(crate) fn wide_image_format(&self, mut t: u32) -> Option<bool> {
        while let Some(SType::Array { elem, .. } | SType::RuntimeArray { elem }) = self.types.get(&t) {
            t = *elem;
        }
        match self.types.get(&t) {
            Some(SType::Image { format: 40 | 41, mode: 2, .. }) => Some(false),
            Some(SType::Image { format: 0, mode: 2, sampled, .. }) => matches!(self.types.get(sampled), Some(SType::Int { width: 64, .. })).then_some(true),
            _ => None,
        }
    }

    /// GLSL-level type (reflection, builtin emitter).
    pub(crate) fn gtype(&mut self, id: u32) -> R<GType> {
        self.enter()?;
        let r = self.gtype_inner(id);
        self.leave();
        r
    }

    fn gtype_inner(&mut self, id: u32) -> R<GType> {
        let t = self.t(id)?;
        match t {
            SType::Void => Ok(GType::Void),
            SType::Bool | SType::Int { .. } | SType::Float { .. } => Ok(GType::Scalar(self.scalar_kind_of(id).unwrap_or(ScalarKind::Float))),
            SType::Vector { comp, n } => Ok(vec(self.scalar_kind_of(comp).unwrap_or(ScalarKind::Float), n as u32)),
            SType::Matrix { col, n } => {
                let r = self.comp_count(col)?;
                Ok(GType::Matrix(MatrixType { c: n as u32, r: r as u32, row_major: false, d: self.is_double(col), h: false }))
            }
            SType::Array { elem, len } => Ok(GType::Array(Rc::new(self.gtype(elem)?), len)),
            SType::RuntimeArray { elem } => Ok(GType::Array(Rc::new(self.gtype(elem)?), -1)),
            SType::Struct { members } => {
                let fns = self.field_names(id)?;
                let mut fields = Vec::new();
                for (i, m) in members.iter().enumerate() {
                    fields.push(StructField { name: fns[i].clone(), ty: self.gtype(*m)?, precision: None });
                }
                Ok(GType::Struct(Rc::new(StructType { name: self.struct_name(id), fields })))
            }
            // A device address, as a block member: the 64-bit integer it is stored as.
            SType::Pointer { sc: crate::spirv::spirv::StorageClass::PhysicalStorageBuffer, .. } => Ok(GType::Scalar(ScalarKind::Uint64)),
            SType::SampledImage { image } => Ok(GType::Sampler(self.sampler_gtype(image)?)),
            SType::Image { mode, .. } => {
                if mode == 2 {
                    Ok(GType::Image(self.image_gtype(id)?))
                } else {
                    Ok(GType::Sampler(self.sampler_gtype(id)?))
                }
            }
            o => fail(format!("type {} has no GLSL equivalent", o.k())),
        }
    }

    pub(crate) fn is_opaque_type(&self, id: u32) -> bool {
        if self.enter().is_err() {
            self.overflow.set(true);
            return false;
        }
        let r = self.is_opaque_inner(id);
        self.leave();
        r
    }

    fn is_opaque_inner(&self, id: u32) -> bool {
        match self.types.get(&id) {
            None => false,
            Some(SType::Image { .. } | SType::Sampler | SType::SampledImage { .. }) => true,
            Some(SType::Array { elem, .. } | SType::RuntimeArray { elem }) => self.is_opaque_type(*elem),
            _ => false,
        }
    }

    /// Whether WGSL can hold a value of the type, written as `T()` when it is undefined: not an image, a sampler, a pointer
    /// that is no variable pointer, an array without a size, nor a structure or array made of one.
    pub(crate) fn has_value_form(&self, id: u32) -> bool {
        if self.enter().is_err() {
            self.overflow.set(true);
            return false;
        }
        let r = match self.types.get(&id) {
            Some(SType::Bool | SType::Int { .. } | SType::Float { .. } | SType::Vector { .. } | SType::Matrix { .. } | SType::CoopMat { .. }) => true,
            Some(SType::Array { elem, .. }) => self.has_value_form(*elem),
            Some(SType::Struct { members }) => members.iter().all(|m| self.has_value_form(*m)),
            Some(SType::Pointer { .. }) => self.is_dyn_ptr_type(id),
            _ => false,
        };
        self.leave();
        r
    }

    /// Values that are tracked textually (pointers and opaque handles) rather than bound to WGSL lets.
    pub(crate) fn is_textual_type(&self, id: u32) -> bool {
        match self.types.get(&id) {
            None => false,
            Some(t) => matches!(t, SType::Pointer { .. }) || self.is_opaque_type(id),
        }
    }

    // ===========================================================================
    // Constants

    pub(crate) fn const_code(&mut self, id: u32) -> R<String> {
        let Some(c) = self.consts.get(&id) else { return Err(CompileError::internal("Cannot read properties of undefined (reading 'type')")) };
        let (cty, cv) = (c.ty, c.v.clone());
        let t = self.t(cty)?;
        if matches!(t, SType::Bool | SType::Int { .. } | SType::Float { .. }) {
            return self.literal(cty, &cv);
        }
        if let Some(n) = self.const_names.get(&id) {
            return Ok(n.clone());
        }
        if let SType::Array { elem, .. } = t {
            if self.is_long_array(cty) {
                return self.big_const(id, elem, &cv);
            }
        }
        self.non_finite = false;
        let lit = self.literal(cty, &cv)?;
        // Non-finite floats are runtime expressions (WGSL const evaluation rejects them).
        if self.non_finite {
            return Ok(lit);
        }
        let n = format!("c{id}");
        self.const_names.insert(id, n.clone());
        let ty = self.wt(cty)?;
        let lit2 = self.literal(cty, &cv)?;
        self.global_decls.push(format!("const {n}: {ty} = {lit2};"));
        Ok(n)
    }

    /// The scalar elements of a value of the type (a 64-bit integer or float is two words).
    fn scalar_weight(&self, ty: u32, depth: u32) -> i64 {
        if depth > 8 {
            return 1;
        }
        match self.types.get(&ty) {
            Some(SType::Int { width: 64, .. } | SType::Float { width: 64 }) => 2,
            Some(SType::Vector { comp, n }) => i64::from(*n).max(1) * self.scalar_weight(*comp, depth + 1),
            Some(SType::Matrix { col, n }) => i64::from(*n).max(1) * self.scalar_weight(*col, depth + 1),
            Some(SType::Array { elem, len }) => (*len).max(1) * self.scalar_weight(*elem, depth + 1),
            Some(SType::Struct { members }) => members.iter().map(|m| self.scalar_weight(*m, depth + 1)).sum::<i64>().max(1),
            _ => 1,
        }
    }

    /// Whether the type is an array that WGSL cannot hold as a value (see [`MAX_SCALARS`]).
    pub(crate) fn is_long_array(&self, ty: u32) -> bool {
        matches!(self.types.get(&ty), Some(SType::Array { elem, len }) if (*len).max(0).saturating_mul(self.scalar_weight(*elem, 0)) > MAX_SCALARS)
    }

    /// Whether the constant is an array that WGSL cannot hold as a value.
    pub(crate) fn is_big_const(&self, id: u32) -> bool {
        self.consts.get(&id).is_some_and(|c| self.is_long_array(c.ty))
    }

    /// The items in a chunk of a long constant array of `elem` (a multiple of four, for the items that are packed).
    pub(crate) fn chunk_items(&self, elem: u32) -> usize {
        let items = (CHUNK_SCALARS / self.scalar_weight(elem, 0).max(1)).max(1) as usize;
        if items >= 4 {
            items / 4 * 4
        } else {
            items
        }
    }

    /// A constant array longer than WGSL allows an array to be: its items are declared in chunks (`c<id>_<k>`), and the name
    /// stands for them all. The one use is a store of the whole array to a block in memory ([`Self::raw_store`] stores the chunks).
    /// The items of 8 and 16 bits are packed into words (a constant is copied to private memory of every invocation, which a
    /// word per item would fill beyond what a GPU thread has).
    fn big_const(&mut self, id: u32, elem: u32, v: &CVal) -> R<String> {
        let name = format!("c{id}");
        self.const_names.insert(id, name.clone());
        self.big_consts.insert(name.clone(), id);
        let CVal::A(items) = v else { return Err(CompileError::internal("(v || []).map is not a function")) };
        if self.features.const_pool && self.poolable(elem) {
            let mut bases = Vec::new();
            for chunk in items.chunks(self.chunk_items(elem)) {
                bases.push(self.const_pool.len());
                self.pool_chunk(elem, chunk);
            }
            self.big_bases.insert(name.clone(), bases);
            return Ok(name);
        }
        let packed = self.big_packing(elem);
        let et = self.wt(elem)?;
        for (k, chunk) in items.chunks(self.chunk_items(elem)).enumerate() {
            if let Some((width, _)) = packed {
                let per = (32 / width) as usize;
                let mut words = Vec::with_capacity(chunk.len().div_ceil(per));
                for group in chunk.chunks(per) {
                    let mut word = 0u32;
                    for (j, x) in group.iter().enumerate() {
                        word |= (cval_number(x) as i64 as u32 & ((1u32 << width) - 1)) << (j as u32 * width);
                    }
                    words.push(format!("{word}u"));
                }
                self.global_decls.push(format!("const {name}_{k}: array<u32, {}> = array<u32, {}>({});", words.len(), words.len(), words.join(", ")));
                continue;
            }
            let mut parts = Vec::with_capacity(chunk.len());
            for x in chunk {
                parts.push(self.literal(elem, x)?);
            }
            self.global_decls.push(format!("const {name}_{k}: array<{et}, {}> = array<{et}, {}>({});", chunk.len(), chunk.len(), parts.join(", ")));
        }
        Ok(name)
    }

    /// Whether the items of a long constant array of `elem` can be words of the pool: integers and floats of 8, 16 (integers), 32 and
    /// 64 bits.
    fn poolable(&self, elem: u32) -> bool {
        matches!(self.types.get(&elem), Some(SType::Int { width: 8 | 16 | 32 | 64, .. } | SType::Float { width: 32 | 64 }))
    }

    /// Appends the words of a chunk of items of `elem` (see [`Self::poolable`]) to the pool: packed as [`Self::big_item`] reads them.
    fn pool_chunk(&mut self, elem: u32, chunk: &[CVal]) {
        let words = &mut self.const_pool;
        match self.types.get(&elem) {
            Some(SType::Int { width: width @ (8 | 16), .. }) => {
                let width = *width as u32;
                for group in chunk.chunks((32 / width) as usize) {
                    let mut word = 0u32;
                    for (j, x) in group.iter().enumerate() {
                        word |= (cval_number(x) as i64 as u32 & ((1u32 << width) - 1)) << (j as u32 * width);
                    }
                    words.push(word);
                }
            }
            Some(SType::Int { width: 32, .. }) => words.extend(chunk.iter().map(|x| cval_number(x) as i64 as u32)),
            Some(SType::Float { width: 32 }) => {
                let flush = self.ftz32;
                words.extend(chunk.iter().map(|x| {
                    let f = cval_number(x);
                    (if flush && f != 0.0 && f.abs() < f64::from(f32::MIN_POSITIVE) { 0.0f64.copysign(f) } else { f } as f32).to_bits()
                }));
            }
            Some(SType::Int { width: 64, .. }) => {
                for x in chunk {
                    let big = match x {
                        CVal::S(ConstScalar::Big(b)) => *b,
                        CVal::S(ConstScalar::Num(n)) if n.is_finite() => *n as i128,
                        CVal::S(ConstScalar::Bool(b)) => *b as i128,
                        _ => 0,
                    } as u64;
                    words.extend([big as u32, (big >> 32) as u32]);
                }
            }
            Some(SType::Float { width: 64 }) => {
                for x in chunk {
                    let (lo, hi) = crate::fp64::dwords(cval_number(x));
                    words.extend([lo, hi]);
                }
            }
            _ => {}
        }
    }

    /// The expression for the item `i` of the chunk of the long constant array that starts at the word `base` of the pool.
    fn pool_item(&self, elem: u32, base: usize, i: &str) -> String {
        let word = |at: String| format!("vk_kc[{base}u + {at}]");
        match self.types.get(&elem) {
            Some(SType::Int { width: width @ (8 | 16), signed }) => {
                let (width, per) = (*width as u32, 32 / *width as u32);
                let u = format!("(({} >> ((({i}) % {per}u) * {width}u)) & {}u)", word(format!("({i}) / {per}u")), (1u64 << width) - 1);
                if *signed {
                    format!("(bitcast<i32>({u} << {}u) >> {}u)", 32 - width, 32 - width)
                } else {
                    u
                }
            }
            Some(SType::Int { width: 32, signed: true }) => format!("bitcast<i32>({})", word(format!("({i})"))),
            Some(SType::Float { width: 32 }) => format!("bitcast<f32>({})", word(format!("({i})"))),
            Some(SType::Int { width: 64, .. } | SType::Float { width: 64 }) => format!("vec2<u32>({}, {})", word(format!("({i}) * 2u")), word(format!("({i}) * 2u + 1u"))),
            _ => word(format!("({i})")),
        }
    }

    /// The width and signedness of the items of a long constant array that are packed into words (integers of 8 and 16 bits).
    fn big_packing(&self, elem: u32) -> Option<(u32, bool)> {
        match self.types.get(&elem) {
            Some(SType::Int { width, signed }) if *width == 8 || *width == 16 => Some((*width as u32, *signed)),
            _ => None,
        }
    }

    /// The WGSL expression for the item `i` (an expression of a `u32`) of the chunk `k` of the long constant array `name`.
    pub(crate) fn big_item(&self, name: &str, elem: u32, k: usize, i: &str) -> String {
        if let Some(base) = self.big_bases.get(name).and_then(|b| b.get(k)) {
            return self.pool_item(elem, *base, i);
        }
        let Some((width, signed)) = self.big_packing(elem) else { return format!("{name}_{k}[{i}]") };
        let per = 32 / width;
        let u = format!("(({name}_{k}[{i} / {per}u] >> (({i} % {per}u) * {width}u)) & {}u)", (1u64 << width) - 1);
        if signed {
            format!("(bitcast<i32>({u} << {}u) >> {}u)", 32 - width, 32 - width)
        } else {
            u
        }
    }

    pub(crate) fn literal(&mut self, ty: u32, v: &CVal) -> R<String> {
        self.enter()?;
        let r = self.literal_inner(ty, v);
        self.leave();
        r
    }

    fn literal_inner(&mut self, ty: u32, v: &CVal) -> R<String> {
        let t = self.t(ty)?;
        let items = |v: &CVal| -> R<Vec<CVal>> {
            match v {
                CVal::A(a) => Ok(a.clone()),
                _ => Err(CompileError::internal("(v || []).map is not a function")),
            }
        };
        match t {
            SType::Bool => Ok(if cval_truthy(v) { "true" } else { "false" }.into()),
            SType::Int { width, signed } => {
                if width == 64 {
                    let big = match v {
                        CVal::S(ConstScalar::Big(b)) => *b,
                        CVal::S(ConstScalar::Num(n)) if n.is_finite() && n.fract() == 0.0 => *n as i128,
                        CVal::S(ConstScalar::Bool(b)) => *b as i128,
                        _ => return Err(CompileError::internal("The number cannot be converted to a BigInt because it is not an integer")),
                    };
                    return Ok(lconst(big));
                }
                Ok(int_literal(cval_number(v), if signed { ScalarKind::Int } else { ScalarKind::Uint }))
            }
            SType::Float { width } => {
                let mut f = cval_number(v);
                if width == 64 {
                    return Ok(dconst(f));
                }
                // (A denormal constant is flushed where the entry point flushes denormals.)
                if (width == 32 && self.ftz32 && f != 0.0 && f.abs() < f64::from(f32::MIN_POSITIVE))
                    || (width == 16 && self.ftz16 && f != 0.0 && f.abs() < 6.103515625e-5)
                {
                    f = 0.0f64.copysign(f);
                }
                if f.is_finite() {
                    return Ok(float_literal(f));
                }
                self.non_finite = true;
                if !self.struct_done.contains("spvFBits") {
                    self.struct_done.insert("spvFBits".into());
                    self.global_decls.push("var<private> spvFBits: vec3<u32> = vec3<u32>(0x7f800000u, 0xff800000u, 0x7fc00000u);".into());
                }
                // A NaN with a payload or a sign is the quiet NaN with its bits flipped.
                let bits = (f as f32).to_bits();
                if f.is_nan() && bits != 0x7fc0_0000 {
                    return Ok(format!("bitcast<f32>(spvFBits.z ^ 0x{:x}u)", bits ^ 0x7fc0_0000));
                }
                Ok(format!("bitcast<f32>(spvFBits.{})", if f.is_nan() { 'z' } else if f > 0.0 { 'x' } else { 'y' }))
            }
            SType::Vector { comp, .. } => {
                let head = self.wt(ty)?;
                let mut parts = Vec::new();
                for x in items(v)? {
                    parts.push(self.literal(comp, &x)?);
                }
                Ok(format!("{head}({})", parts.join(", ")))
            }
            SType::Matrix { col, .. } => {
                let head = self.wt(ty)?;
                let mut parts = Vec::new();
                for x in items(v)? {
                    parts.push(self.literal(col, &x)?);
                }
                Ok(format!("{head}({})", parts.join(", ")))
            }
            // (Double vectors / matrices are arrays: the same constructor syntax.)
            SType::Array { elem, .. } | SType::CoopMat { elem, .. } => {
                let head = self.wt(ty)?;
                let mut parts = Vec::new();
                for x in items(v)? {
                    parts.push(self.literal(elem, &x)?);
                }
                Ok(format!("{head}({})", parts.join(", ")))
            }
            SType::Struct { members } => {
                let head = self.wt(ty)?;
                let mut parts = Vec::new();
                for (i, x) in items(v)?.iter().enumerate() {
                    let m = members.get(i).copied().unwrap_or(UNDEF);
                    parts.push(self.literal(m, x)?);
                }
                Ok(format!("{head}({})", parts.join(", ")))
            }
            _ => fail("unsupported constant type"),
        }
    }
}
