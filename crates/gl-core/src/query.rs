//! `glGet*`: typed values and their conversions to the requested type (GL 4.6 section 2.2.2 and table 22.1).

use crate::context::Profile;
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// One state value, before conversion to the type the application asked for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Value {
    Bool(bool),
    Int(i64),
    Enum(u32),
    Float(f64),
    /// A color or depth component: [-1, 1] maps to the full range of a signed integer.
    Normalized(f64),
    /// A bit mask: integer queries read it as a signed 32-bit value (all ones is -1), float queries as unsigned.
    Mask(u32),
}

/// Most values any phase-1 query returns.
const MAX_VALUES: usize = 64;

/// The values of one query (no heap).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Values {
    vals: [Value; MAX_VALUES],
    len: usize,
}

impl Values {
    pub(crate) fn new(vals: &[Value]) -> Self {
        assert!(vals.len() <= MAX_VALUES, "too many values");
        let mut v = Values { vals: [Value::Int(0); MAX_VALUES], len: vals.len() };
        v.vals[..vals.len()].copy_from_slice(vals);
        v
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[Value] {
        &self.vals[..self.len]
    }

    /// Converts to integers (as many as fit in `out`).
    pub fn write_i32(&self, out: &mut [i32]) {
        for (o, v) in out.iter_mut().zip(self.as_slice()) {
            *o = to_i32(*v);
        }
    }

    /// Converts to 64-bit integers (normalized values use the 32-bit mapping).
    pub fn write_i64(&self, out: &mut [i64]) {
        for (o, v) in out.iter_mut().zip(self.as_slice()) {
            *o = match v {
                Value::Normalized(_) => i64::from(to_i32(*v)),
                Value::Bool(b) => i64::from(*b),
                Value::Int(i) => *i,
                Value::Mask(m) => i64::from(*m as i32),
                Value::Enum(e) => i64::from(*e),
                Value::Float(f) => round_away(*f) as i64,
            };
        }
    }

    pub fn write_f32(&self, out: &mut [f32]) {
        for (o, v) in out.iter_mut().zip(self.as_slice()) {
            *o = to_f64(*v) as f32;
        }
    }

    pub fn write_f64(&self, out: &mut [f64]) {
        for (o, v) in out.iter_mut().zip(self.as_slice()) {
            *o = to_f64(*v);
        }
    }

    /// Converts to `GLboolean` (0 or 1).
    pub fn write_bool(&self, out: &mut [u8]) {
        for (o, v) in out.iter_mut().zip(self.as_slice()) {
            *o = u8::from(to_bool(*v));
        }
    }
}

/// Rounds to nearest, ties away from zero.
fn round_away(f: f64) -> f64 {
    f.round()
}

fn to_i32(v: Value) -> i32 {
    match v {
        Value::Bool(b) => i32::from(b),
        Value::Int(i) => i.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32,
        Value::Enum(e) => e.min(i32::MAX as u32) as i32,
        Value::Mask(m) => m as i32,
        // Saturating cast: NaN becomes 0.
        Value::Float(f) => round_away(f) as i32,
        // (c * (2^32 - 1) - 1) / 2, rounded half up so that 0 maps to 0.
        Value::Normalized(c) => (((c * 4_294_967_295.0 - 1.0) / 2.0) + 0.5).floor() as i32,
    }
}

fn to_f64(v: Value) -> f64 {
    match v {
        Value::Bool(b) => f64::from(u8::from(b)),
        Value::Int(i) => i as f64,
        Value::Enum(e) => f64::from(e),
        Value::Mask(m) => f64::from(m),
        Value::Float(f) | Value::Normalized(f) => f,
    }
}

fn to_bool(v: Value) -> bool {
    match v {
        Value::Bool(b) => b,
        Value::Int(i) => i != 0,
        Value::Enum(e) => e != 0,
        Value::Mask(m) => m != 0,
        Value::Float(f) | Value::Normalized(f) => f != 0.0,
    }
}

impl Context {
    /// The value(s) of an indexed state variable (`glGet*i_v`).
    pub fn get_indexed(&mut self, pname: GLenum, index: u32) -> GlResult<Values> {
        if let Some(r) = crate::compat::get_indexed(self, pname, index) {
            return r;
        }
        if let Some(r) = crate::state::get::get_indexed(self, pname, index) {
            return r;
        }
        if let Some(r) = crate::buffers::get_indexed(self, pname, index) {
            return r;
        }
        if let Some(r) = crate::vertex::get_indexed(self, pname, index) {
            return r;
        }
        if let Some(r) = crate::textures::get_indexed(self, pname, index) {
            return r;
        }
        if let Some(r) = crate::limits::get_indexed(self, pname, index) {
            return r;
        }
        Err(GlError::invalid_enum(format!("glGet*i_v: invalid pname 0x{pname:04X}")))
    }

    /// The value(s) of a state variable (`glGet*`).
    pub fn get(&mut self, pname: GLenum) -> GlResult<Values> {
        use Value::*;
        if self.removed_query(pname) {
            return Err(GlError::invalid_enum(format!("glGet: invalid pname 0x{pname:04X}")));
        }
        if let Some(r) = crate::compat::get_state(self, pname) {
            return r;
        }
        // Capabilities are queryable with glGet too.
        if crate::state::CAPS.contains(&pname) && self.cap_ok(pname) {
            return Ok(Values::new(&[Bool(self.is_enabled(pname)?)]));
        }
        let s = &self.state;
        if let Some(v) = s.pixel_store_value(pname).filter(|_| !(pname == GL_PACK_INVERT_MESA && self.attribs.profile == Profile::Es)) {
            return Ok(Values::new(&[v]));
        }
        if let Some(v) = self.hint_value(pname) {
            return Ok(Values::new(&[v]));
        }
        if let Some(r) = crate::legacy_hints::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::legacy_ff::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::legacy_sgi::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::legacy_arrays::get_state(self, pname) {
            return r;
        }
        // Subsystem state (each subsystem answers its own pnames).
        if let Some(r) = crate::state::get::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::buffers::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::textures::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::framebuffers::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::vertex::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::xfb::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::limits::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::mesh::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::programs::get_state(self, pname) {
            return r;
        }
        if let Some(r) = crate::debug_api::get_state(self, pname) {
            return r;
        }
        let s = &self.state;
        let a = &self.attribs;
        let limits = self.limits();
        let int = |i: i32| Int(i64::from(i));
        let max_2d = limits.max_texture_dimension_2d.min(i32::MAX as u64) as i64;
        let one = |v: Value| Ok(Values::new(&[v]));
        match pname {
            // ARB_color_buffer_float (compatibility): queried clamped while fragment color clamping applies.
            GL_COLOR_CLEAR_VALUE => {
                let clamp = self.border_query_clamped();
                Ok(Values::new(&s.clear_color.map(|c| Normalized(f64::from(if clamp { c.clamp(0.0, 1.0) } else { c })))))
            }
            GL_DEPTH_CLEAR_VALUE => one(Normalized(s.clear_depth)),
            GL_STENCIL_CLEAR_VALUE => one(int(s.clear_stencil)),
            GL_DEPTH_WRITEMASK => one(Bool(s.depth_mask)),
            GL_MAJOR_VERSION => one(Int(if self.is_native_es() { i64::from(self.es_version() / 100) } else if self.gl31_compat() { 3 } else { 4 })),
            GL_MINOR_VERSION => one(Int(if self.is_native_es() { i64::from(self.es_version() / 10 % 10) } else if self.gl31_compat() { 1 } else { 6 })),
            // OpenGL 3.1 has no profiles: a 3.1 context answers the core bit. (As the TS engine, ES contexts answer the
            // core bit too.)
            GL_CONTEXT_PROFILE_MASK => one(Int(if self.is_compat() && !self.gl31_compat() {
                i64::from(GL_CONTEXT_COMPATIBILITY_PROFILE_BIT)
            } else {
                i64::from(GL_CONTEXT_CORE_PROFILE_BIT)
            })),
            // (A context is flushed when it is released: nothing asks otherwise.)
            GL_CONTEXT_RELEASE_BEHAVIOR => one(Int(i64::from(GL_CONTEXT_RELEASE_BEHAVIOR_FLUSH))),
            GL_CONTEXT_FLAGS => one(Int(i64::from(
                if a.forward_compatible { GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT } else { 0 }
                    | if a.debug { GL_CONTEXT_FLAG_DEBUG_BIT } else { 0 }
                    | if a.robust_access { GL_CONTEXT_FLAG_ROBUST_ACCESS_BIT } else { 0 }
                    | if a.no_error { GL_CONTEXT_FLAG_NO_ERROR_BIT } else { 0 },
            ))),
            GL_NUM_EXTENSIONS => one(Int(self.strings.extension_count() as i64)),
            // NV_occlusion_query: the bits of the pixel counter (that of GL_SAMPLES_PASSED) and the active query.
            GL_PIXEL_COUNTER_BITS_NV if !self.is_es() => one(Int(32)),
            GL_CURRENT_OCCLUSION_QUERY_ID_NV if !self.is_es() => one(Int(i64::from(self.queries.active_query(GL_SAMPLES_PASSED).unwrap_or(0)))),
            GL_NUM_SHADING_LANGUAGE_VERSIONS => one(Int(self.strings.glsl_version_count() as i64)),
            GL_NUM_SPIR_V_EXTENSIONS => one(Int(self.strings.spirv_extension_count() as i64)),
            GL_MAX_VIEWPORT_DIMS => Ok(Values::new(&[Int(max_2d), Int(max_2d)])),
            GL_MAX_TEXTURE_SIZE | GL_MAX_RENDERBUFFER_SIZE => one(Int(max_2d.min(crate::textures::MAX_2D_TEXTURE_SIZE as i64))),
            GL_DOUBLEBUFFER => one(Bool(true)),
            _ => Err(GlError::invalid_enum(format!("glGet: invalid pname 0x{pname:04X}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{test_context, test_context_with};

    fn i32s(v: &Values) -> Vec<i32> {
        let mut o = vec![0; v.len()];
        v.write_i32(&mut o);
        o
    }

    #[test]
    fn normalized_to_int() {
        let v = Values::new(&[Value::Normalized(1.0), Value::Normalized(-1.0), Value::Normalized(0.0), Value::Normalized(0.5)]);
        assert_eq!(i32s(&v), vec![i32::MAX, i32::MIN, 0, 1_073_741_824 - 1]);
        let mut o = [0i64; 4];
        v.write_i64(&mut o);
        assert_eq!(o, [i32::MAX as i64, i32::MIN as i64, 0, 1_073_741_823]);
        let mut f = [0f32; 4];
        v.write_f32(&mut f);
        assert_eq!(f, [1.0, -1.0, 0.0, 0.5]);
    }

    #[test]
    fn float_rounding_and_clamping() {
        let v = Values::new(&[
            Value::Float(0.5),
            Value::Float(-0.5),
            Value::Float(2.4),
            Value::Float(-2.6),
            Value::Float(1e20),
            Value::Float(-1e20),
            Value::Float(f64::NAN),
        ]);
        assert_eq!(i32s(&v), vec![1, -1, 2, -3, i32::MAX, i32::MIN, 0]);
        let mut b = [9u8; 7];
        v.write_bool(&mut b);
        assert_eq!(b, [1, 1, 1, 1, 1, 1, 1]);
        let mut o = [0i64; 5];
        v.write_i64(&mut o);
        assert_eq!(o[4], 100_000_000_000_000_000_000i128.min(i64::MAX as i128) as i64);
    }

    #[test]
    fn bools_ints_enums() {
        let v = Values::new(&[Value::Bool(true), Value::Bool(false), Value::Int(-7), Value::Enum(GL_RGBA), Value::Int(0)]);
        assert_eq!(i32s(&v), vec![1, 0, -7, GL_RGBA as i32, 0]);
        let mut f = [9f64; 5];
        v.write_f64(&mut f);
        assert_eq!(f, [1.0, 0.0, -7.0, GL_RGBA as f64, 0.0]);
        let mut b = [9u8; 5];
        v.write_bool(&mut b);
        assert_eq!(b, [1, 0, 1, 1, 0]);
        let mut short = [0i32; 2];
        v.write_i32(&mut short);
        assert_eq!(short, [1, 0]);
        assert_eq!(v.len(), 5);
        assert_eq!(Value::Int(1 << 40), Value::Int(1 << 40));
        let big = Values::new(&[Value::Int(1 << 40)]);
        assert_eq!(i32s(&big), vec![i32::MAX]);
    }

    #[test]
    fn get_state() {
        let (mut c, _) = test_context();
        assert_eq!(i32s(&c.get(GL_VIEWPORT).unwrap()), vec![0, 0, 64, 64]);
        assert_eq!(i32s(&c.get(GL_SCISSOR_BOX).unwrap()), vec![0, 0, 64, 64]);
        assert_eq!(c.get(GL_DEPTH_CLEAR_VALUE).unwrap().as_slice(), &[Value::Normalized(1.0)]);
        assert_eq!(c.get(GL_COLOR_WRITEMASK).unwrap().as_slice(), &[Value::Bool(true); 4]);
        assert_eq!(i32s(&c.get(GL_STENCIL_WRITEMASK).unwrap()), vec![-1]);
        assert_eq!(c.get(GL_DITHER).unwrap().as_slice(), &[Value::Bool(true)]);
        assert_eq!(i32s(&c.get(GL_MAJOR_VERSION).unwrap()), vec![4]);
        assert_eq!(i32s(&c.get(GL_MINOR_VERSION).unwrap()), vec![6]);
        assert_eq!(i32s(&c.get(GL_CONTEXT_PROFILE_MASK).unwrap()), vec![GL_CONTEXT_CORE_PROFILE_BIT as i32]);
        assert_eq!(i32s(&c.get(GL_CONTEXT_FLAGS).unwrap()), vec![0]);
        // (the extensions of the implemented functionality: see strings.rs; the compressed texture extensions on a device without features included)
        assert_eq!(i32s(&c.get(GL_NUM_EXTENSIONS).unwrap()), vec![248]);
        assert_eq!(i32s(&c.get(GL_MAX_VIEWPORT_DIMS).unwrap()), vec![8192, 8192]);
        assert_eq!(i32s(&c.get(GL_MAX_TEXTURE_SIZE).unwrap()), vec![8192]);
        assert_eq!(i32s(&c.get(GL_PACK_ALIGNMENT).unwrap()), vec![4]);
        assert_eq!(c.get(GL_UNPACK_SWAP_BYTES).unwrap().as_slice(), &[Value::Bool(false)]);
        assert_eq!(c.get(GL_IMPLEMENTATION_COLOR_READ_TYPE).unwrap().as_slice(), &[Value::Enum(GL_UNSIGNED_BYTE)]);
        assert_eq!(c.get(GL_DOUBLEBUFFER).unwrap().as_slice(), &[Value::Bool(true)]);
        assert_eq!(c.get(GL_RED_BITS).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.get(0x1234).unwrap_err().code, GL_INVALID_ENUM);
        c.clear_color(0.0, 1.0, 0.5, -1.0);
        let mut f = [0f32; 4];
        c.get(GL_COLOR_CLEAR_VALUE).unwrap().write_f32(&mut f);
        assert_eq!(f, [0.0, 1.0, 0.5, -1.0]);
    }

    #[test]
    fn get_state_compat_and_flags() {
        let (mut c, _) = test_context_with(|a| {
            a.profile = Profile::Compatibility;
            a.debug = true;
            a.forward_compatible = true;
            a.stencil = false;
        });
        assert_eq!(i32s(&c.get(GL_CONTEXT_PROFILE_MASK).unwrap()), vec![2]);
        assert_eq!(i32s(&c.get(GL_CONTEXT_FLAGS).unwrap()), vec![3]);
        assert_eq!(i32s(&c.get(GL_RED_BITS).unwrap()), vec![8]);
        assert_eq!(i32s(&c.get(GL_DEPTH_BITS).unwrap()), vec![24]);
        assert_eq!(i32s(&c.get(GL_STENCIL_BITS).unwrap()), vec![0]);
        assert_eq!(i32s(&c.get(GL_NUM_EXTENSIONS).unwrap()), vec![399]);
        // Native OpenGL ES 3.2 (its own list: ES + ES_MORE + the astc_hdr of a device without ASTC).
        let (mut ne, _) = test_context_with(|a| {
            a.profile = crate::context::Profile::Es;
            a.api_gles = true;
            a.major = 3;
            a.minor = 2;
        });
        assert_eq!(i32s(&ne.get(GL_NUM_EXTENSIONS).unwrap()), vec![173]);
        let (mut es, _) = test_context_with(|a| {
        a.profile = Profile::Es;
        a.api_gles = true;
    });
        assert_eq!(i32s(&es.get(GL_CONTEXT_PROFILE_MASK).unwrap()), vec![1]);
    }
}
