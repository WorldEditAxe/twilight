//! Compatibility-profile fixed-function state beyond the conventional arrays: GL_EXT_coordinate_frame,
//! GL_INTEL_parallel_arrays, GL_IBM_vertex_array_lists, GL_SUN_global_alpha, GL_3DFX_tbuffer, GL_EXT_vertex_weighting,
//! GL_ARB_vertex_blend and GL_ARB_matrix_palette.
//!
//! The current tangent, binormal, weight and matrix index are conventional attribute slots (`ff_attrib::TANGENT`,
//! `BINORMAL`, `WEIGHT`, `MATRIX_INDEX`), so glBegin / glEnd and display lists record them like glNormal3f. The
//! coordinate frame spec defines no fixed-function output that reads tangent or binormal, so their arrays only hold
//! their state.
//!
//! The gathered arrays ([`Gather`]) keep their pointers next to the conventional array of their slot: parallel arrays
//! read their component pointers at draw time (the draw gathers them, `client_draw.rs`), and the list arrays re-read
//! their list entry before every draw (entry 0, or the element of the glMultiModeDraw*IBM sub-draw).
//!
//! Vertex blending: the weights and matrix indices are the slots of the weight and matrix index attributes; the extra
//! modelview matrices and the palette are stacks here ([`LegacyFf`]); the vertex shader generator blends them
//! (`gl_shader::ff::FFBlend`), and their matrices reach the program as uniform columns ([`Context::write_blend_uniforms`]).

use std::sync::Arc;

use crate::compat::legacy_vertex_types::{type_bytes, ArraySpec, LegacyArray, S_BINORMAL, S_COLOR, S_COLOR2, S_EDGE, S_FOG, S_INDEX, S_MATRIX_INDEX, S_NORMAL, S_TANGENT, S_TEX, S_WEIGHT};
use crate::draw::{DrawOpts, Indices};
use crate::enums::*;
use crate::ff::math::Mat4;
use crate::ff::MatrixStack;
use crate::query::{Value, Values};
use crate::types::GLenum;
use crate::vertex::S_VERTEX_ARRAY;
use crate::{Context, GlError, GlResult};
use gl_shader::ff::FFBlend;

/// Bytes of one client pointer.
const PTR_BYTES: usize = std::mem::size_of::<usize>();
/// GL_MAX_VERTEX_UNITS_ARB (the vertex weights and matrix indices are vec4 attributes).
pub const MAX_VERTEX_UNITS: usize = 4;
/// GL_MAX_PALETTE_MATRICES_ARB.
pub const MAX_PALETTE_MATRICES: usize = 16;
/// The depth of the blend matrix stacks (MAX_MODELVIEW_STACK_DEPTH and GL_MAX_MATRIX_PALETTE_STACK_DEPTH_ARB).
const BLEND_STACK_DEPTH: usize = 32;
/// MODELVIEW1_ARB .. MODELVIEW31_ARB.
const MODELVIEW_UNITS: usize = 31;

/// How the client arrays of a conventional slot are gathered at draw time.
#[derive(Clone, Debug)]
pub(crate) enum Gather {
    /// GL_INTEL_parallel_arrays: one client pointer per component, taken when the pointer command is called; `array` is
    /// the address of the application's pointer array (GetPointerv returns it).
    Parallel { pointers: Vec<usize>, array: usize },
    /// GL_IBM_vertex_array_lists: the array pointers are the entries of the list at `list`, `ptr_stride` bytes apart.
    List { list: usize, ptr_stride: i64 },
}

/// The conventional array a pointer command names (the texture coordinate array is the client active texture's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrayKind {
    Vertex,
    Normal,
    Color,
    SecondaryColor,
    Index,
    TexCoord,
    EdgeFlag,
    FogCoord,
}

/// The replacement code array of GL_SUN_triangle_list (`glReplacementCodePointerSUN`).
#[derive(Clone, Copy, Debug, Default)]
pub struct CodeArray {
    /// `glEnableClientState(GL_REPLACEMENT_CODE_ARRAY_SUN)`.
    pub(crate) enabled: bool,
    pub(crate) ty: GLenum,
    pub(crate) stride: i32,
    pub(crate) pointer: usize,
    pub(crate) buffer: u32,
}

/// The per-context state of this module's extensions.
#[derive(Clone, Debug)]
pub struct LegacyFf {
    /// GL_SUN_triangle_list: the current replacement code (`glReplacementCodeuiSUN` ...; initially REPLACE_OLDEST_SUN).
    pub(crate) replacement_code: u32,
    /// GL_SUN_triangle_list: the replacement code array.
    pub(crate) code_array: CodeArray,
    /// `glEnable(GL_GLOBAL_ALPHA_SUN)`.
    pub(crate) global_alpha_enabled: bool,
    /// `glGlobalAlphaFactor*SUN`: the alpha that replaces the primary color's alpha.
    pub(crate) global_alpha_factor: f32,
    /// `glTbufferMask3DFX`: TBUFFER_WRITE_MASK_3DFX (initially all ones).
    pub(crate) tbuffer_mask: u32,
    /// `glEnable(VERTEX_WEIGHTING_EXT)`.
    pub(crate) vertex_weighting: bool,
    /// `glEnable(VERTEX_BLEND_ARB)`.
    pub(crate) vertex_blend: bool,
    /// `glEnable(WEIGHT_SUM_UNITY_ARB)`.
    pub(crate) weight_sum_unity: bool,
    /// ACTIVE_VERTEX_UNITS_ARB (set by glVertexBlendARB).
    pub(crate) active_units: usize,
    /// `glEnable(MATRIX_PALETTE_ARB)`.
    pub(crate) palette_enabled: bool,
    /// CURRENT_PALETTE_MATRIX_ARB.
    pub(crate) current_palette: usize,
    /// MODELVIEW1_ARB .. MODELVIEW31_ARB (index: unit - 1).
    pub(crate) modelview_units: Vec<MatrixStack>,
    /// The palette matrices (GL_MATRIX_PALETTE_ARB mode selects `current_palette`).
    pub(crate) palettes: Vec<MatrixStack>,
}

impl Default for LegacyFf {
    fn default() -> Self {
        Self {
            replacement_code: GL_REPLACE_OLDEST_SUN,
            code_array: CodeArray { ty: GL_UNSIGNED_INT, ..CodeArray::default() },
            global_alpha_enabled: false,
            global_alpha_factor: 1.0,
            tbuffer_mask: u32::MAX,
            vertex_weighting: false,
            vertex_blend: false,
            weight_sum_unity: false,
            active_units: 1,
            palette_enabled: false,
            current_palette: 0,
            modelview_units: (0..MODELVIEW_UNITS).map(|_| MatrixStack::new(BLEND_STACK_DEPTH)).collect(),
            palettes: (0..MAX_PALETTE_MATRICES).map(|_| MatrixStack::new(BLEND_STACK_DEPTH)).collect(),
        }
    }
}

impl LegacyFf {
    /// The blend the vertex shader generates for the state.
    pub(crate) fn blend_key(&self) -> FFBlend {
        if self.vertex_blend && self.palette_enabled {
            FFBlend::Palette { units: self.active_units as u8, palette: MAX_PALETTE_MATRICES as u8 }
        } else if self.vertex_blend {
            FFBlend::Units(self.active_units as u8)
        } else if self.vertex_weighting {
            FFBlend::Weighting
        } else {
            FFBlend::Off
        }
    }
}

/// The unit (1..=31) a MODELVIEWn_ARB / MODELVIEWn_EXT matrix mode names (MODELVIEW0 is the ordinary modelview).
fn modelview_unit(mode: GLenum) -> Option<usize> {
    match mode {
        GL_MODELVIEW1_ARB => Some(1),
        m if (0x8722..=0x873f).contains(&m) => Some((m - 0x8722) as usize + 2),
        _ => None,
    }
}

/// Whether a matrix mode names one of the blend matrix stacks (MODELVIEW1.. or the palette).
pub(crate) fn is_blend_mode(mode: GLenum) -> bool {
    mode == GL_MATRIX_PALETTE_ARB || modelview_unit(mode).is_some()
}

/// The blend matrix stack a matrix mode names.
pub(crate) fn blend_stack_mut(lf: &mut LegacyFf, mode: GLenum) -> Option<&mut MatrixStack> {
    if mode == GL_MATRIX_PALETTE_ARB {
        let p = lf.current_palette;
        return lf.palettes.get_mut(p);
    }
    let u = modelview_unit(mode)?;
    lf.modelview_units.get_mut(u - 1)
}

/// The blend matrix stack a matrix mode names (read only).
pub(crate) fn blend_stack(lf: &LegacyFf, mode: GLenum) -> Option<&MatrixStack> {
    if mode == GL_MATRIX_PALETTE_ARB {
        return lf.palettes.get(lf.current_palette);
    }
    let u = modelview_unit(mode)?;
    lf.modelview_units.get(u - 1)
}

/// The 3x3 normal matrix of `m` (column-major): the transpose of the inverse of its upper-left 3x3 (identity when that
/// is singular).
fn normal_matrix(m: &Mat4) -> [f32; 9] {
    // a(r, c): row r, column c of the upper-left 3x3.
    let a = |r: usize, c: usize| m[c * 4 + r];
    // The determinant of the 2x2 minor without row r and column c.
    let minor = |r: usize, c: usize| -> f64 {
        let rows: Vec<usize> = (0..3).filter(|&x| x != r).collect();
        let cols: Vec<usize> = (0..3).filter(|&x| x != c).collect();
        a(rows[0], cols[0]) * a(rows[1], cols[1]) - a(rows[0], cols[1]) * a(rows[1], cols[0])
    };
    let det = a(0, 0) * minor(0, 0) - a(0, 1) * minor(0, 1) + a(0, 2) * minor(0, 2);
    if det == 0.0 || !det.is_finite() {
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    }
    let mut out = [0f32; 9];
    for c in 0..3 {
        for r in 0..3 {
            let sign = if (r + c) % 2 == 0 { 1.0 } else { -1.0 };
            out[c * 3 + r] = (sign * minor(r, c) / det) as f32;
        }
    }
    out
}

/// The sizes and types a parallel-array pointer command accepts for a slot (INTEL_parallel_arrays).
fn parallel_limits(slot: usize) -> (&'static [i32], &'static [GLenum]) {
    match slot {
        S_NORMAL => (&[3], &[GL_BYTE, GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE]),
        S_COLOR => (&[3, 4], &[GL_BYTE, GL_UNSIGNED_BYTE, GL_SHORT, GL_UNSIGNED_SHORT, GL_INT, GL_UNSIGNED_INT, GL_FLOAT, GL_DOUBLE]),
        s if (S_TEX..S_TEX + 8).contains(&s) => (&[1, 2, 3, 4], &[GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE]),
        _ => (&[2, 3, 4], &[GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE]),
    }
}

/// The sizes and types a vertex array list command accepts for a slot (IBM_vertex_array_lists).
fn list_limits(slot: usize) -> (&'static [i32], &'static [GLenum]) {
    match slot {
        S_NORMAL => (&[3], &[GL_BYTE, GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE]),
        S_COLOR | S_COLOR2 => (&[3, 4], &[GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE]),
        S_FOG => (&[1], &[GL_FLOAT, GL_DOUBLE]),
        S_INDEX => (&[1], &[GL_UNSIGNED_BYTE, GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE]),
        S_EDGE => (&[1], &[GL_UNSIGNED_BYTE]),
        s if (S_TEX..S_TEX + 8).contains(&s) => (&[1, 2, 3, 4], &[GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE]),
        _ => (&[2, 3, 4], &[GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE]),
    }
}

impl Context {
    /// The conventional slot of an array kind (texture coordinates: the client active texture).
    fn array_kind_slot(&self, kind: ArrayKind) -> usize {
        match kind {
            ArrayKind::Vertex => S_VERTEX_ARRAY,
            ArrayKind::Normal => S_NORMAL,
            ArrayKind::Color => S_COLOR,
            ArrayKind::SecondaryColor => S_COLOR2,
            ArrayKind::Index => S_INDEX,
            ArrayKind::TexCoord => S_TEX + self.compat.imm.client_active_texture,
            ArrayKind::EdgeFlag => S_EDGE,
            ArrayKind::FogCoord => S_FOG,
        }
    }

    /// `glTangent3*EXT` / `glBinormal3*EXT`: sets the current tangent (or binormal) from three components.
    pub fn coordinate_frame_cmd(&mut self, cmd: &str, binormal: bool, v: [f64; 3]) -> GlResult<()> {
        self.compat_only(cmd)?;
        let slot = if binormal { S_BINORMAL } else { S_TANGENT };
        self.legacy_attrib(slot, [v[0], v[1], v[2], 1.0]);
        Ok(())
    }

    /// `glTangentPointerEXT` / `glBinormalPointerEXT`: a three-component client array of the tangent or binormal.
    pub fn coordinate_frame_pointer(&mut self, cmd: &str, binormal: bool, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only(cmd)?;
        if ![GL_BYTE, GL_SHORT, GL_INT, GL_FLOAT, GL_DOUBLE].contains(&ty) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid type 0x{ty:x}")));
        }
        if stride < 0 {
            return Err(GlError::invalid_value(format!("{cmd}: negative stride")));
        }
        let slot = if binormal { S_BINORMAL } else { S_TANGENT };
        self.legacy_pointer(cmd, slot, 3, ty, stride, pointer)
    }

    /// The INTEL_parallel_arrays pointer commands (`glVertexPointervINTEL` ...): `pointers` holds the `size` component
    /// pointers (`array` is the application's pointer array). The first component's pointer is the array's pointer.
    pub fn parallel_pointer(&mut self, cmd: &str, kind: ArrayKind, size: i32, ty: GLenum, pointers: Vec<usize>, array: usize) -> GlResult<()> {
        self.compat_only(cmd)?;
        let slot = self.array_kind_slot(kind);
        let (sizes, types) = parallel_limits(slot);
        if !sizes.contains(&size) {
            return Err(GlError::invalid_value(format!("{cmd}: invalid size {size}")));
        }
        if !types.contains(&ty) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid type 0x{ty:x}")));
        }
        if pointers.len() != size as usize {
            return Err(GlError::invalid_value(format!("{cmd}: the pointer array must have {size} entries")));
        }
        self.legacy_pointer(cmd, slot, size, ty, 0, pointers[0])?;
        self.compat.imm.gather.insert(slot, Gather::Parallel { pointers, array });
        Ok(())
    }

    /// The IBM_vertex_array_lists pointer commands: `list` is the application's array of pointers, `ptr_stride` the
    /// distance in bytes between its entries (0: every primitive uses entry 0).
    pub fn array_list_pointer(&mut self, cmd: &str, kind: ArrayKind, size: i32, ty: GLenum, stride: i32, list: usize, ptr_stride: i32) -> GlResult<()> {
        self.compat_only(cmd)?;
        let slot = self.array_kind_slot(kind);
        let (sizes, types) = list_limits(slot);
        if !sizes.contains(&size) {
            return Err(GlError::invalid_value(format!("{cmd}: invalid size {size}")));
        }
        if !types.contains(&ty) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid type 0x{ty:x}")));
        }
        let first = self.list_entry(list, 0, i64::from(ptr_stride));
        self.store_legacy_pointer(cmd, slot, size, ty, stride, first)?;
        // The list stride is used as given: 0 means no stride (every primitive reads the same element).
        self.vertex.current_vao_mut().bindings[slot].stride = stride;
        self.compat.imm.gather.insert(slot, Gather::List { list, ptr_stride: i64::from(ptr_stride) });
        Ok(())
    }

    /// The pointer stored at entry `element` of an array list (0 when unreadable).
    fn list_entry(&self, list: usize, element: i64, ptr_stride: i64) -> usize {
        if list == 0 {
            return 0;
        }
        let at = if ptr_stride == 0 { 0 } else { element * ptr_stride };
        match self.read_client(list, at, PTR_BYTES) {
            Some(b) => {
                let mut v = [0u8; PTR_BYTES];
                v.copy_from_slice(&b);
                usize::from_ne_bytes(v)
            }
            None => 0,
        }
    }

    /// Sets the list element the next draw reads (the i-th sub-draw of glMultiModeDraw*IBM; 0 after the call).
    pub fn set_array_list_index(&mut self, index: usize) {
        self.compat.imm.list_index = index;
        if index == 0 {
            self.resolve_array_lists();
        }
    }

    /// Before a draw: each list array's pointer becomes the entry the draw reads (`list_index`), read from the list now.
    pub(crate) fn resolve_array_lists(&mut self) {
        let lists: Vec<(usize, usize, i64)> = self
            .compat
            .imm
            .gather
            .iter()
            .filter_map(|(&slot, g)| match *g {
                Gather::List { list, ptr_stride } if list != 0 => Some((slot, list, ptr_stride)),
                _ => None,
            })
            .collect();
        for (slot, list, ptr_stride) in lists {
            let a: LegacyArray = self.legacy_array(slot);
            if a.buffer != 0 {
                continue;
            }
            let entry = self.list_entry(list, self.compat.imm.list_index as i64, ptr_stride);
            LegacyArray::set(self.vertex.current_vao_mut(), slot, a.size, a.ty, a.stride, a.buffer, entry);
            self.vertex.current_vao_mut().bindings[slot].stride = a.stride;
        }
    }

    /// `glGlobalAlphaFactor*SUN`: the factor is stored as given (the spec defines no range or conversion).
    pub fn global_alpha_factor_cmd(&mut self, cmd: &str, factor: f64) -> GlResult<()> {
        self.compat_only(cmd)?;
        self.legacy_ff.global_alpha_factor = factor as f32;
        Ok(())
    }

    /// `glTbufferMask3DFX`.
    pub fn tbuffer_mask_cmd(&mut self, mask: u32) -> GlResult<()> {
        self.compat_only("glTbufferMask3DFX")?;
        if self.compat.imm.imm.is_some() {
            return Err(GlError::invalid_operation("glTbufferMask3DFX: between glBegin and glEnd"));
        }
        self.legacy_ff.tbuffer_mask = mask;
        Ok(())
    }

    /// `glVertexWeightfEXT`: the current vertex weight.
    pub fn vertex_weight_cmd(&mut self, weight: f64) -> GlResult<()> {
        self.compat_only("glVertexWeightfEXT")?;
        self.legacy_attrib(S_WEIGHT, [weight, 0.0, 0.0, 1.0]);
        Ok(())
    }

    /// `glWeight*vARB` (`weights`: `size` values; the rest of the units are 0, or the remainder with WEIGHT_SUM_UNITY).
    pub fn weights_cmd(&mut self, cmd: &str, weights: &[f64]) -> GlResult<()> {
        self.compat_only(cmd)?;
        let size = weights.len();
        if size == 0 || size > MAX_VERTEX_UNITS {
            return Err(GlError::invalid_value(format!("{cmd}: invalid size {size}")));
        }
        if size == MAX_VERTEX_UNITS && self.legacy_ff.weight_sum_unity {
            return Err(GlError::invalid_value(format!("{cmd}: WEIGHT_SUM_UNITY_ARB needs fewer than MAX_VERTEX_UNITS weights")));
        }
        let mut v = [0.0; 4];
        v[..size].copy_from_slice(weights);
        if self.legacy_ff.weight_sum_unity {
            v[size] = 1.0 - weights.iter().sum::<f64>();
        }
        self.legacy_attrib(S_WEIGHT, v);
        Ok(())
    }

    /// `glMatrixIndex*vARB`.
    pub fn matrix_indices_cmd(&mut self, cmd: &str, indices: &[f64]) -> GlResult<()> {
        self.compat_only(cmd)?;
        let size = indices.len();
        if size == 0 || size > MAX_VERTEX_UNITS {
            return Err(GlError::invalid_value(format!("{cmd}: invalid size {size}")));
        }
        if size == MAX_VERTEX_UNITS && self.legacy_ff.weight_sum_unity {
            return Err(GlError::invalid_value(format!("{cmd}: WEIGHT_SUM_UNITY_ARB needs fewer than MAX_VERTEX_UNITS indices")));
        }
        let mut v = [0.0; 4];
        v[..size].copy_from_slice(indices);
        self.legacy_attrib(S_MATRIX_INDEX, v);
        Ok(())
    }

    /// `glVertexBlendARB`.
    pub fn vertex_blend_cmd(&mut self, count: i32) -> GlResult<()> {
        self.compat_only("glVertexBlendARB")?;
        if self.compat.imm.imm.is_some() {
            return Err(GlError::invalid_operation("glVertexBlendARB: between glBegin and glEnd"));
        }
        if count <= 0 || count as usize > MAX_VERTEX_UNITS {
            return Err(GlError::invalid_value(format!("glVertexBlendARB: invalid count {count}")));
        }
        self.legacy_ff.active_units = count as usize;
        Ok(())
    }

    /// `glCurrentPaletteMatrixARB`.
    pub fn current_palette_cmd(&mut self, index: i32) -> GlResult<()> {
        self.compat_only("glCurrentPaletteMatrixARB")?;
        if index < 0 || index as usize >= MAX_PALETTE_MATRICES {
            return Err(GlError::invalid_value(format!("glCurrentPaletteMatrixARB: invalid index {index}")));
        }
        self.legacy_ff.current_palette = index as usize;
        Ok(())
    }

    /// `glWeightPointerARB` (the weight array of vertex blending).
    pub fn weight_pointer_cmd(&mut self, cmd: &str, size: i32, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only(cmd)?;
        if !(1..=MAX_VERTEX_UNITS as i32).contains(&size) {
            return Err(GlError::invalid_value(format!("{cmd}: invalid size {size}")));
        }
        if ![GL_BYTE, GL_UNSIGNED_BYTE, GL_SHORT, GL_UNSIGNED_SHORT, GL_INT, GL_UNSIGNED_INT, GL_FLOAT, GL_DOUBLE].contains(&ty) {
            return Err(GlError::invalid_enum(format!("{cmd}: invalid type 0x{ty:x}")));
        }
        self.legacy_pointer(cmd, S_WEIGHT, size, ty, stride, pointer)
    }

    /// `glVertexWeightPointerEXT`: one float weight per vertex.
    pub fn vertex_weight_pointer_cmd(&mut self, size: i32, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only("glVertexWeightPointerEXT")?;
        if size != 1 {
            return Err(GlError::invalid_value(format!("glVertexWeightPointerEXT: invalid size {size}")));
        }
        if ty != GL_FLOAT {
            return Err(GlError::invalid_enum(format!("glVertexWeightPointerEXT: invalid type 0x{ty:x}")));
        }
        self.legacy_pointer("glVertexWeightPointerEXT", S_WEIGHT, 1, GL_FLOAT, stride, pointer)
    }

    /// `glMatrixIndexPointerARB`.
    pub fn matrix_index_pointer_cmd(&mut self, size: i32, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only("glMatrixIndexPointerARB")?;
        if !(1..=MAX_VERTEX_UNITS as i32).contains(&size) {
            return Err(GlError::invalid_value(format!("glMatrixIndexPointerARB: invalid size {size}")));
        }
        if ![GL_UNSIGNED_BYTE, GL_UNSIGNED_SHORT, GL_UNSIGNED_INT].contains(&ty) {
            return Err(GlError::invalid_enum(format!("glMatrixIndexPointerARB: invalid type 0x{ty:x}")));
        }
        self.legacy_pointer("glMatrixIndexPointerARB", S_MATRIX_INDEX, size, ty, stride, pointer)
    }

    /// The uniforms of the blend matrices of the program `prog` (`gl_shader::ff::FFBlend`): each matrix as vec4 columns
    /// and its normal matrix as vec3 columns.
    pub(crate) fn write_blend_uniforms(&mut self, prog: u32, b: FFBlend) {
        let lf = &self.legacy_ff;
        let mats: Vec<(String, String, Mat4)> = match b {
            FFBlend::Off => vec![],
            FFBlend::Weighting => vec![("_ff_bm1".into(), "_ff_bn1".into(), *lf.modelview_units[0].top())],
            FFBlend::Units(n) => (1..n as usize).map(|i| (format!("_ff_bm{i}"), format!("_ff_bn{i}"), *lf.modelview_units[i - 1].top())).collect(),
            FFBlend::Palette { palette, .. } => {
                (0..palette as usize).map(|k| (format!("_ff_pm{k}"), format!("_ff_pn{k}"), *lf.palettes[k].top())).collect()
            }
        };
        for (m, nm, mat) in mats {
            for c in 0..4 {
                let col: Vec<f32> = mat[c * 4..c * 4 + 4].iter().map(|&x| x as f32).collect();
                self.set_internal_uniform_f(prog, &format!("{m}c{c}"), &col);
            }
            let n = normal_matrix(&mat);
            for c in 0..3 {
                self.set_internal_uniform_f(prog, &format!("{nm}c{c}"), &n[c * 3..c * 3 + 3]);
            }
        }
    }
}

/// The triangles of a GL_SUN_triangle_list stream, as stream positions (three per triangle), for the replacement code
/// of each vertex. The first two vertices start a triangle, and the code of the third one assembles it: RESTART_SUN
/// starts again (the next two vertices take no code), REPLACE_OLDEST_SUN flips the order and drops the oldest vertex,
/// and REPLACE_MIDDLE_SUN drops the middle one. Any other code (0 is not defined by the spec) acts as REPLACE_MIDDLE.
pub fn triangle_list_assembly(codes: &[u32]) -> Vec<[usize; 3]> {
    let mut tris = Vec::new();
    // Phase: 0 takes A, 1 takes B, 2 takes C and emits, 3 reads the codes of the following vertices.
    let (mut phase, mut a, mut b) = (0u8, 0usize, 0usize);
    let mut flip = false;
    let tri = |a: usize, b: usize, c: usize, flip: bool| if flip { [b, a, c] } else { [a, b, c] };
    for (i, &code) in codes.iter().enumerate() {
        match phase {
            0 => {
                a = i;
                phase = 1;
            }
            1 => {
                b = i;
                phase = 2;
            }
            2 => {
                tris.push(tri(a, b, i, flip));
                phase = 3;
            }
            _ => match code {
                GL_RESTART_SUN => {
                    a = i;
                    flip = false;
                    phase = 1;
                }
                GL_REPLACE_OLDEST_SUN => {
                    flip = !flip;
                    tris.push(tri(a, b, i, flip));
                    a = b;
                    b = i;
                }
                _ => {
                    tris.push(tri(a, b, i, flip));
                    b = i;
                }
            },
        }
    }
    tris
}

/// The value of a replacement code of type `ty` at byte `off` of `raw` (0 when out of range).
fn code_at(raw: &[u8], off: i64, ty: GLenum) -> u32 {
    let Ok(off) = usize::try_from(off) else { return 0 };
    let n = type_bytes(ty);
    match raw.get(off..off + n) {
        Some(b) if n == 1 => u32::from(b[0]),
        Some(b) if n == 2 => u32::from(u16::from_le_bytes([b[0], b[1]])),
        Some(b) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        None => 0,
    }
}

impl Context {
    /// `glReplacementCodeuiSUN` and the other replacement code commands: the current code.
    pub fn replacement_code_cmd(&mut self, code: u32) {
        self.legacy_ff.replacement_code = code;
    }

    /// `glReplacementCodePointerSUN`.
    pub fn replacement_code_pointer_cmd(&mut self, ty: GLenum, stride: i32, pointer: usize) -> GlResult<()> {
        self.compat_only("glReplacementCodePointerSUN")?;
        if ![GL_UNSIGNED_BYTE, GL_UNSIGNED_SHORT, GL_UNSIGNED_INT].contains(&ty) {
            return Err(GlError::invalid_enum(format!("glReplacementCodePointerSUN: invalid type 0x{ty:x}")));
        }
        if stride < 0 {
            return Err(GlError::invalid_value("glReplacementCodePointerSUN: negative stride"));
        }
        let buffer = self.bound_buffer_name(GL_ARRAY_BUFFER);
        self.legacy_ff.code_array = CodeArray { enabled: self.legacy_ff.code_array.enabled, ty, stride, pointer, buffer };
        Ok(())
    }

    /// The replacement codes of the stream positions whose vertices are `ids`: the code array's elements, or the
    /// current code for all of them when the array is not enabled.
    fn stream_codes(&self, ids: &[u32]) -> GlResult<Vec<u32>> {
        let ca = self.legacy_ff.code_array;
        if !ca.enabled {
            return Ok(vec![self.legacy_ff.replacement_code; ids.len()]);
        }
        let (Some(&lo), Some(&hi)) = (ids.iter().min(), ids.iter().max()) else { return Ok(Vec::new()) };
        let eb = type_bytes(ca.ty) as i64;
        let stride = if ca.stride == 0 { eb } else { i64::from(ca.stride) };
        let spec = ArraySpec { buffer: ca.buffer, pointer: ca.pointer, offset: 0, stride, size: 1, ty: ca.ty, normalized: false };
        let raw = self
            .read_array(&spec, i64::from(lo), i64::from(hi))
            .ok_or_else(|| GlError::invalid_operation("glDraw*: the replacement code array memory is not available"))?;
        Ok(ids.iter().map(|&id| code_at(&raw, (i64::from(id) - i64::from(lo)) * stride, ca.ty)).collect())
    }

    /// Draws the vertices `ids` (in order) as triangles, with the options of the draw `opts` (client indices).
    fn draw_vertex_ids(&mut self, func: &str, mode: GLenum, ids: &[u32], opts: &DrawOpts) -> GlResult<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
        let o = DrawOpts {
            first: 0,
            count: ids.len() as i64,
            indices: Indices::Client(Arc::from(bytes)),
            index_type: Some(GL_UNSIGNED_INT),
            ..opts.clone()
        };
        self.draw(func, mode, o)
    }

    /// `glDrawArrays` / `glDrawElements` with GL_TRIANGLE_LIST_SUN: the replacement codes of the vertices assemble the
    /// triangles, which are drawn as GL_TRIANGLES (`legacy_pre_draw`).
    pub(crate) fn triangle_list_draw(&mut self, func: &str, opts: &DrawOpts) -> GlResult<()> {
        let ids: Vec<u32> = if opts.index_type.is_some() {
            match self.legacy_index_values(opts) {
                Some((vals, _)) => vals,
                None => return Ok(()),
            }
        } else {
            (0..opts.count.max(0)).map(|p| (opts.first + p) as u32).collect()
        };
        let codes = self.stream_codes(&ids)?;
        let flat: Vec<u32> = triangle_list_assembly(&codes).into_iter().flatten().map(|p| ids[p]).collect();
        self.draw_vertex_ids(func, GL_TRIANGLES, &flat, &DrawOpts { instances: opts.instances, base_instance: opts.base_instance, ..DrawOpts::default() })
    }

    /// `glDrawMeshArraysSUN`: the rows of `width` vertices of the enabled arrays (from `first`), joined into quads
    /// (GL_QUAD_MESH_SUN) or into two triangles each (GL_TRIANGLE_MESH_SUN; the spec does not give the triangles, so
    /// each quad is split along its (a, d) diagonal).
    pub fn draw_mesh_arrays_cmd(&mut self, mode: GLenum, first: i32, count: i32, width: i32) -> GlResult<()> {
        self.compat_only("glDrawMeshArraysSUN")?;
        if self.compat.imm.imm.is_some() {
            return Err(GlError::invalid_operation("glDrawMeshArraysSUN: between glBegin and glEnd"));
        }
        if mode != GL_QUAD_MESH_SUN && mode != GL_TRIANGLE_MESH_SUN {
            return Err(GlError::invalid_enum(format!("glDrawMeshArraysSUN: invalid mode 0x{mode:x}")));
        }
        if first < 0 || count < 0 {
            return Err(GlError::invalid_value("glDrawMeshArraysSUN: negative first or count"));
        }
        if width <= 0 || count % width != 0 {
            return Err(GlError::invalid_value("glDrawMeshArraysSUN: count is not a multiple of width"));
        }
        let rows = count / width;
        let (w, first) = (width as u32, first as u32);
        let mut ids: Vec<u32> = Vec::new();
        let mut draw_mode = GL_QUADS;
        if mode == GL_TRIANGLE_MESH_SUN {
            draw_mode = GL_TRIANGLES;
        }
        for r in 0..rows.saturating_sub(1) as u32 {
            for c in 0..w.saturating_sub(1) {
                let a = first + r * w + c;
                let (b, d, e) = (a + 1, a + w + 1, a + w);
                if mode == GL_QUAD_MESH_SUN {
                    ids.extend([a, b, d, e]);
                } else {
                    ids.extend([a, b, d, a, d, e]);
                }
            }
        }
        self.draw_vertex_ids("glDrawMeshArraysSUN", draw_mode, &ids, &DrawOpts { instances: 1, ..DrawOpts::default() })
    }

    /// `glEnableClientState(GL_REPLACEMENT_CODE_ARRAY_SUN)` (`false`: not that capability).
    pub(crate) fn set_code_array_enabled(&mut self, cap: GLenum, on: bool) -> bool {
        if cap != GL_REPLACEMENT_CODE_ARRAY_SUN {
            return false;
        }
        self.legacy_ff.code_array.enabled = on;
        true
    }
}

/// `glEnable` / `glDisable` of this module's capabilities (`None`: not one of them).
pub(crate) fn set_cap(ctx: &mut Context, cap: GLenum, on: bool) -> Option<GlResult<()>> {
    if !ctx.is_compat() {
        return None;
    }
    match cap {
        GL_PARALLEL_ARRAYS_INTEL => ctx.compat.imm.parallel_mode = on,
        GL_GLOBAL_ALPHA_SUN => ctx.legacy_ff.global_alpha_enabled = on,
        GL_VERTEX_WEIGHTING_EXT => ctx.legacy_ff.vertex_weighting = on,
        GL_VERTEX_BLEND_ARB => ctx.legacy_ff.vertex_blend = on,
        GL_WEIGHT_SUM_UNITY_ARB => ctx.legacy_ff.weight_sum_unity = on,
        GL_MATRIX_PALETTE_ARB => ctx.legacy_ff.palette_enabled = on,
        _ => return None,
    }
    Some(Ok(()))
}

/// `glIsEnabled` of this module's capabilities.
pub(crate) fn is_enabled(ctx: &Context, cap: GLenum) -> Option<GlResult<bool>> {
    if !ctx.is_compat() {
        return None;
    }
    Some(Ok(match cap {
        GL_PARALLEL_ARRAYS_INTEL => ctx.compat.imm.parallel_mode,
        GL_GLOBAL_ALPHA_SUN => ctx.legacy_ff.global_alpha_enabled,
        GL_VERTEX_WEIGHTING_EXT => ctx.legacy_ff.vertex_weighting,
        GL_VERTEX_BLEND_ARB => ctx.legacy_ff.vertex_blend,
        GL_WEIGHT_SUM_UNITY_ARB => ctx.legacy_ff.weight_sum_unity,
        GL_MATRIX_PALETTE_ARB => ctx.legacy_ff.palette_enabled,
        GL_REPLACEMENT_CODE_ARRAY_SUN => ctx.legacy_ff.code_array.enabled,
        _ => return None,
    }))
}

/// The conventional slot a parallel-array pointer token names.
fn parallel_token_slot(pname: GLenum, texture_unit: usize) -> Option<usize> {
    Some(match pname {
        GL_VERTEX_ARRAY_PARALLEL_POINTERS_INTEL => S_VERTEX_ARRAY,
        GL_NORMAL_ARRAY_PARALLEL_POINTERS_INTEL => S_NORMAL,
        GL_COLOR_ARRAY_PARALLEL_POINTERS_INTEL => S_COLOR,
        GL_TEXTURE_COORD_ARRAY_PARALLEL_POINTERS_INTEL => S_TEX + texture_unit,
        _ => return None,
    })
}

/// The conventional slot a vertex array list pointer token names.
fn list_token_slot(pname: GLenum, texture_unit: usize) -> Option<usize> {
    Some(match pname {
        GL_VERTEX_ARRAY_LIST_IBM => S_VERTEX_ARRAY,
        GL_NORMAL_ARRAY_LIST_IBM => S_NORMAL,
        GL_COLOR_ARRAY_LIST_IBM => S_COLOR,
        GL_INDEX_ARRAY_LIST_IBM => S_INDEX,
        GL_TEXTURE_COORD_ARRAY_LIST_IBM => S_TEX + texture_unit,
        GL_EDGE_FLAG_ARRAY_LIST_IBM => S_EDGE,
        GL_FOG_COORDINATE_ARRAY_LIST_IBM => S_FOG,
        GL_SECONDARY_COLOR_ARRAY_LIST_IBM => S_COLOR2,
        _ => return None,
    })
}

/// The conventional slot a vertex array list stride token names.
fn list_stride_token_slot(pname: GLenum, texture_unit: usize) -> Option<usize> {
    Some(match pname {
        GL_VERTEX_ARRAY_LIST_STRIDE_IBM => S_VERTEX_ARRAY,
        GL_NORMAL_ARRAY_LIST_STRIDE_IBM => S_NORMAL,
        GL_COLOR_ARRAY_LIST_STRIDE_IBM => S_COLOR,
        GL_INDEX_ARRAY_LIST_STRIDE_IBM => S_INDEX,
        GL_TEXTURE_COORD_ARRAY_LIST_STRIDE_IBM => S_TEX + texture_unit,
        GL_EDGE_FLAG_ARRAY_LIST_STRIDE_IBM => S_EDGE,
        GL_FOG_COORDINATE_ARRAY_LIST_STRIDE_IBM => S_FOG,
        GL_SECONDARY_COLOR_ARRAY_LIST_STRIDE_IBM => S_COLOR2,
        _ => return None,
    })
}

/// The conventional slot of a vertex blend array pointer token (`GetPointerv`).
fn blend_pointer_slot(pname: GLenum) -> Option<usize> {
    Some(match pname {
        GL_WEIGHT_ARRAY_POINTER_ARB | GL_VERTEX_WEIGHT_ARRAY_POINTER_EXT => S_WEIGHT,
        GL_MATRIX_INDEX_ARRAY_POINTER_ARB => S_MATRIX_INDEX,
        _ => return None,
    })
}

/// `glGetPointerv` of the parallel, list and vertex blend array pointer tokens: the array's pointer (the application's
/// pointer array for the parallel arrays, the list for the list arrays; 0 when the slot has none).
pub(crate) fn pointer_query(ctx: &Context, pname: GLenum) -> Option<GlResult<usize>> {
    if !ctx.is_compat() {
        return None;
    }
    if let Some(slot) = blend_pointer_slot(pname) {
        return Some(Ok(ctx.legacy_array(slot).pointer));
    }
    if pname == GL_REPLACEMENT_CODE_ARRAY_POINTER_SUN {
        return Some(Ok(ctx.legacy_ff.code_array.pointer));
    }
    let unit = ctx.compat.imm.client_active_texture;
    if let Some(slot) = parallel_token_slot(pname, unit) {
        return Some(Ok(match ctx.compat.imm.gather.get(&slot) {
            Some(Gather::Parallel { array, .. }) => *array,
            _ => 0,
        }));
    }
    let slot = list_token_slot(pname, unit)?;
    Some(Ok(match ctx.compat.imm.gather.get(&slot) {
        Some(Gather::List { list, .. }) => *list,
        _ => 0,
    }))
}

/// The state of this module for glGet*.
pub(crate) fn get_state(ctx: &mut Context, pname: GLenum) -> Option<GlResult<Values>> {
    if !ctx.is_compat() {
        return None;
    }
    let unit = ctx.compat.imm.client_active_texture;
    let vec3 = |ctx: &Context, slot: usize| -> Values {
        let v: Vec<Value> = ctx.current_attrib(slot).as_doubles()[..3].iter().map(|&x| Value::Float(x)).collect();
        Values::new(&v)
    };
    if let Some(slot) = list_stride_token_slot(pname, unit) {
        let stride = match ctx.compat.imm.gather.get(&slot) {
            Some(Gather::List { ptr_stride, .. }) => *ptr_stride,
            _ => 0,
        };
        return Some(Ok(Values::new(&[Value::Int(stride)])));
    }
    let arr = |ctx: &Context, slot: usize| ctx.legacy_array(slot);
    let int = |x: i32| Value::Int(i64::from(x));
    let lf = &ctx.legacy_ff;
    let blend_array = |slot: usize, size: bool| -> Values {
        let a = ctx.legacy_array(slot);
        if size {
            Values::new(&[int(a.size)])
        } else {
            Values::new(&[int(a.stride)])
        }
    };
    let matrix_values = |m: &Mat4| -> Values {
        let v: Vec<Value> = m.iter().map(|&x| Value::Float(x)).collect();
        Values::new(&v)
    };
    Some(Ok(match pname {
        GL_CURRENT_TANGENT_EXT => vec3(ctx, S_TANGENT),
        GL_CURRENT_BINORMAL_EXT => vec3(ctx, S_BINORMAL),
        GL_REPLACEMENT_CODE_SUN => Values::new(&[int(lf.replacement_code as i32)]),
        GL_REPLACEMENT_CODE_ARRAY_TYPE_SUN => Values::new(&[Value::Enum(lf.code_array.ty)]),
        GL_REPLACEMENT_CODE_ARRAY_STRIDE_SUN => Values::new(&[int(lf.code_array.stride)]),
        GL_TANGENT_ARRAY_TYPE_EXT => Values::new(&[Value::Enum(arr(ctx, S_TANGENT).ty)]),
        GL_TANGENT_ARRAY_STRIDE_EXT => Values::new(&[Value::Int(i64::from(arr(ctx, S_TANGENT).stride))]),
        GL_BINORMAL_ARRAY_TYPE_EXT => Values::new(&[Value::Enum(arr(ctx, S_BINORMAL).ty)]),
        GL_BINORMAL_ARRAY_STRIDE_EXT => Values::new(&[Value::Int(i64::from(arr(ctx, S_BINORMAL).stride))]),
        GL_GLOBAL_ALPHA_FACTOR_SUN => Values::new(&[Value::Float(f64::from(lf.global_alpha_factor))]),
        GL_CURRENT_VERTEX_WEIGHT_EXT => Values::new(&[Value::Float(ctx.current_attrib(S_WEIGHT).as_doubles()[0])]),
        GL_CURRENT_WEIGHT_ARB => {
            let v: Vec<Value> = ctx.current_attrib(S_WEIGHT).as_doubles().iter().map(|&x| Value::Float(x)).collect();
            Values::new(&v)
        }
        GL_CURRENT_MATRIX_INDEX_ARB => Values::new(&[Value::Float(ctx.current_attrib(S_MATRIX_INDEX).as_doubles()[0])]),
        GL_ACTIVE_VERTEX_UNITS_ARB => Values::new(&[int(lf.active_units as i32)]),
        GL_MAX_VERTEX_UNITS_ARB => Values::new(&[int(MAX_VERTEX_UNITS as i32)]),
        GL_CURRENT_PALETTE_MATRIX_ARB => Values::new(&[int(lf.current_palette as i32)]),
        GL_MAX_PALETTE_MATRICES_ARB => Values::new(&[int(MAX_PALETTE_MATRICES as i32)]),
        GL_MAX_MATRIX_PALETTE_STACK_DEPTH_ARB => Values::new(&[int(BLEND_STACK_DEPTH as i32)]),
        GL_WEIGHT_ARRAY_SIZE_ARB | GL_VERTEX_WEIGHT_ARRAY_SIZE_EXT => blend_array(S_WEIGHT, true),
        GL_WEIGHT_ARRAY_STRIDE_ARB | GL_VERTEX_WEIGHT_ARRAY_STRIDE_EXT => blend_array(S_WEIGHT, false),
        GL_WEIGHT_ARRAY_TYPE_ARB | GL_VERTEX_WEIGHT_ARRAY_TYPE_EXT => Values::new(&[Value::Enum(arr(ctx, S_WEIGHT).ty)]),
        GL_MATRIX_INDEX_ARRAY_SIZE_ARB => blend_array(S_MATRIX_INDEX, true),
        GL_MATRIX_INDEX_ARRAY_STRIDE_ARB => blend_array(S_MATRIX_INDEX, false),
        GL_MATRIX_INDEX_ARRAY_TYPE_ARB => Values::new(&[Value::Enum(arr(ctx, S_MATRIX_INDEX).ty)]),
        GL_MODELVIEW1_MATRIX_EXT => matrix_values(lf.modelview_units[0].top()),
        GL_MODELVIEW1_STACK_DEPTH_EXT => Values::new(&[int(lf.modelview_units[0].stack.len() as i32)]),
        _ => return None,
    }))
}

#[cfg(test)]
mod tests {
    use super::ArrayKind;
    use crate::compat::client_arrays::ArrayOp;
    use crate::compat::legacy_vertex_types::{slot_source, ArraySpec};
    use crate::context::test_context_with;
    use crate::enums::*;
    use crate::{ContextAttribs, Profile};

    #[test]
    fn parallel_components_are_gathered_per_element() {
        let (mut c, _) = test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility);
        let x = [1.0f32, 2.0, 3.0];
        let y = [10.0f32, 20.0, 30.0];
        let spec = ArraySpec { buffer: 0, pointer: 0, offset: 0, stride: 0, size: 2, ty: GL_FLOAT, normalized: false };
        let bytes = c.read_parallel(&[x.as_ptr() as usize, y.as_ptr() as usize], &spec, 1, 2).expect("readable");
        let got: Vec<f32> = bytes.chunks(4).map(|b| f32::from_le_bytes(b.try_into().expect("four bytes"))).collect();
        assert_eq!(got, vec![2.0, 20.0, 3.0, 30.0], "element i holds the i-th value of every component");
    }

    #[test]
    fn list_arrays_take_negative_strides_and_fetch_the_elements_in_index_order() {
        let (mut c, _) = test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility);
        let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        // Element 0 is the last triple; a stride of -12 bytes walks back through the array.
        let list = [data[6..].as_ptr() as usize];
        c.enable_client_state(GL_VERTEX_ARRAY, true).expect("enable");
        c.array_list_pointer("glVertexPointerListIBM", ArrayKind::Vertex, 3, GL_FLOAT, -12, list.as_ptr() as usize, 8)
            .expect("a list array takes a negative stride");
        let spec = slot_source(c.vertex.current_vao(), 0).expect("enabled").spec;
        assert_eq!(spec.stride, -12);
        let bytes = c.read_array(&spec, 0, 2).expect("readable");
        let got: Vec<f32> = bytes.chunks(4).map(|b| f32::from_le_bytes(b.try_into().expect("four bytes"))).collect();
        // Element i is at `i * -12` from the pointer: element 0 = [7 8 9], 1 = [4 5 6], 2 = [1 2 3]. The result holds
        // them in index order, element i at `i * 12` bytes.
        assert_eq!(got.len(), 9);
        assert_eq!(&got[0..3], &[7.0, 8.0, 9.0]);
        assert_eq!(&got[3..6], &[4.0, 5.0, 6.0]);
        assert_eq!(&got[6..9], &[1.0, 2.0, 3.0]);
        // glArrayElement fetches the same elements.
        for (i, want) in [[7.0, 8.0, 9.0], [4.0, 5.0, 6.0], [1.0, 2.0, 3.0]].iter().enumerate() {
            let (ops, failed) = c.array_element_ops(i as i64);
            assert!(!failed);
            let e = ops
                .iter()
                .find_map(|op| match *op {
                    ArrayOp::Pos(e, _) => Some(e),
                    _ => None,
                })
                .expect("the position of the element");
            assert_eq!([e[0], e[1], e[2]], *want, "element {i}");
        }
        // A stride of zero is no stride: every element is the first one.
        c.array_list_pointer("glVertexPointerListIBM", ArrayKind::Vertex, 3, GL_FLOAT, 0, list.as_ptr() as usize, 8).expect("zero stride");
        let spec = slot_source(c.vertex.current_vao(), 0).expect("enabled").spec;
        assert_eq!(spec.stride, 0);
        let bytes = c.read_array(&spec, 0, 2).expect("readable");
        assert_eq!(bytes.len(), 12, "the elements all read the same 12 bytes");
        assert_eq!(&bytes[..4], &7.0f32.to_le_bytes());
    }

    #[test]
    fn tbuffer_mask_is_part_of_the_multisample_attribute_group() {
        let (mut c, _) = test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility);
        c.tbuffer_mask_cmd(0x3).expect("the mask");
        // The multisample group is pushed with GL_MULTISAMPLE_BIT_3DFX (the same bit as GL_MULTISAMPLE_BIT_SGIS).
        c.push_attrib(GL_MULTISAMPLE_BIT_3DFX).expect("push");
        c.tbuffer_mask_cmd(0x5).expect("the mask");
        assert_eq!(c.legacy_ff.tbuffer_mask, 0x5);
        c.pop_attrib().expect("pop");
        assert_eq!(c.legacy_ff.tbuffer_mask, 0x3, "popped with the group");
        // Without the bit the mask is not saved.
        c.push_attrib(GL_CURRENT_BIT).expect("push");
        c.tbuffer_mask_cmd(0x7).expect("the mask");
        c.pop_attrib().expect("pop");
        assert_eq!(c.legacy_ff.tbuffer_mask, 0x7);
    }

    #[test]
    fn ordinary_pointers_still_reject_negative_strides() {
        let (mut c, _) = test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility);
        let data = [1.0f32, 2.0, 3.0];
        let err = c.vertex_pointer(3, GL_FLOAT, -12, data.as_ptr() as usize).unwrap_err();
        assert_eq!(err.code, GL_INVALID_VALUE);
    }

    #[test]
    fn global_alpha_key_flag_adds_the_uniform_and_default_shaders_are_unchanged() {
        let (mut c, _) = test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility);
        let default_key = c.ff_fragment_key();
        assert!(!default_key.global_alpha);
        let before = gl_shader::ff::ff_fragment_shader(&default_key);
        c.legacy_ff.global_alpha_enabled = true;
        let key = c.ff_fragment_key();
        assert!(key.global_alpha);
        let shader = gl_shader::ff::ff_fragment_shader(&key);
        assert!(shader.contains("uniform float _ff_global_alpha;"));
        assert!(shader.contains("p.a = _ff_global_alpha;"));
        c.legacy_ff.global_alpha_enabled = false;
        assert_eq!(gl_shader::ff::ff_fragment_shader(&c.ff_fragment_key()), before);
    }

    #[test]
    fn default_vertex_shader_has_no_blend_and_the_blend_keys_declare_their_matrices() {
        let (mut c, _) = test_context_with(|a: &mut ContextAttribs| a.profile = Profile::Compatibility);
        let plain = gl_shader::ff::ff_vertex_shader(&c.ff_vertex_key(&[false; 8]));
        assert!(plain.contains("gl_ModelViewProjectionMatrix * gl_Vertex"));
        assert!(!plain.contains("gl_WeightARB"));
        c.legacy_ff.vertex_weighting = true;
        let weighted = gl_shader::ff::ff_vertex_shader(&c.ff_vertex_key(&[false; 8]));
        assert!(weighted.contains("uniform vec4 _ff_bm1c0;"));
        assert!(weighted.contains("float vw = gl_WeightARB.x;"));
        c.legacy_ff.vertex_blend = true;
        c.legacy_ff.active_units = 2;
        let units = gl_shader::ff::ff_vertex_shader(&c.ff_vertex_key(&[false; 8]));
        assert!(units.contains("eye += gl_WeightARB.y * (_ff_bm1 * gl_Vertex);"));
        c.legacy_ff.palette_enabled = true;
        let palette = gl_shader::ff::ff_vertex_shader(&c.ff_vertex_key(&[false; 8]));
        assert!(palette.contains("uniform vec4 _ff_pm15c3;"));
        assert!(palette.contains("floor(gl_MatrixIndexARB.x + 0.5)"));
    }

    #[test]
    fn normal_matrix_is_the_inverse_transpose() {
        // A scale by (2, 4, 1): the normal matrix scales by (1/2, 1/4, 1).
        let m: [f64; 16] = [2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let n = super::normal_matrix(&m);
        assert_eq!(n, [0.5, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0]);
    }
}

#[cfg(test)]
mod triangle_list_tests {
    use super::triangle_list_assembly as asm;

    #[test]
    fn constant_codes_give_strips_fans_and_separate_triangles() {
        // All REPLACE_OLDEST: a strip (the order flips at each vertex).
        assert_eq!(asm(&[3, 3, 3, 3, 3]), vec![[0, 1, 2], [1, 0, 3], [1, 3, 4]]);
        // All REPLACE_MIDDLE: a fan around the first vertex.
        assert_eq!(asm(&[2, 2, 2, 2, 2]), vec![[0, 1, 2], [0, 1, 3], [0, 3, 4]]);
        // All RESTART: isolated triangles.
        assert_eq!(asm(&[1, 1, 1, 1, 1, 1]), vec![[0, 1, 2], [3, 4, 5]]);
    }

    #[test]
    fn short_streams_and_codes_after_a_restart() {
        assert!(asm(&[]).is_empty());
        assert!(asm(&[3, 3]).is_empty());
        // A restart after one triangle: the next two vertices take no code, and the stream ends without a triangle.
        assert_eq!(asm(&[3, 3, 3, 1, 3]), vec![[0, 1, 2]]);
        // The vertices after a restart ignore their codes.
        assert_eq!(asm(&[0, 0, 0, 1, 0, 0]), vec![[0, 1, 2], [3, 4, 5]]);
    }
}
