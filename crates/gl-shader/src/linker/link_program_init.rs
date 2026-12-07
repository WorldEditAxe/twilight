//! Initial values of default block uniforms (flattened scalars written with the std140 layout). Part of
//! `src/glsl/linker/link-program.ts` (`linkProgram`, "Initial values from uniform initializers").
use crate::consteval::{num, to_big, truthy, ConstScalar};
use crate::jsnum;
use crate::linker::io::LinkError;
use crate::linker::types::{DefaultInit, DefaultMember};
use crate::types::{is64_kind, layout_of, round_up, BlockLayout, GType, ScalarKind};

/// `String(x)` of an initializer scalar (the TS joins `init.v` to compare initializers).
pub(crate) fn js_string(x: &ConstScalar) -> String {
    match x {
        ConstScalar::Num(n) => jsnum::fmt(*n),
        ConstScalar::Bool(b) => b.to_string(),
        ConstScalar::Big(b) => b.to_string(),
    }
}

fn layout_err(e: crate::CompileError) -> LinkError {
    LinkError::new(e.message)
}

/// A little-endian `DataView` over the buffer (writes past its end are dropped; JS would throw a RangeError).
struct Buf {
    data: Vec<u8>,
}

impl Buf {
    fn put(&mut self, off: i64, bytes: &[u8]) {
        if off < 0 {
            return;
        }
        let off = off as usize;
        if off + bytes.len() <= self.data.len() {
            self.data[off..off + bytes.len()].copy_from_slice(bytes);
        }
    }
}

struct Writer<'a> {
    init: &'a [ConstScalar],
    k: usize,
    buf: Buf,
}

impl Writer<'_> {
    fn put(&mut self, t: &GType, off: i64) -> Result<(), LinkError> {
        // (Bindless sampler / image handles: their uvec2 storage.)
        let handle;
        let t = match t {
            GType::Sampler(s) if s.bh => {
                handle = GType::Vector(ScalarKind::Uint, 2);
                &handle
            }
            GType::Image(i) if i.bh => {
                handle = GType::Vector(ScalarKind::Uint, 2);
                &handle
            }
            other => other,
        };
        match t {
            GType::Scalar(s) => {
                let v = self.init.get(self.k);
                self.k += 1;
                match s {
                    ScalarKind::Float => self.buf.put(off, &(num(v) as f32).to_le_bytes()),
                    ScalarKind::Double => self.buf.put(off, &num(v).to_le_bytes()),
                    ScalarKind::Int64 | ScalarKind::Uint64 => self.buf.put(off, &(to_big(v) as u64).to_le_bytes()),
                    ScalarKind::Bool => self.buf.put(off, &(if truthy(v) { 1u32 } else { 0 }).to_le_bytes()),
                    ScalarKind::Uint => self.buf.put(off, &jsnum::to_uint32(num(v)).to_le_bytes()),
                    _ => self.buf.put(off, &jsnum::to_int32(num(v)).to_le_bytes()),
                }
            }
            GType::Vector(s, n) => {
                let cs = if is64_kind(Some(*s)) { 8 } else { 4 };
                for i in 0..*n as i64 {
                    self.put(&GType::Scalar(*s), off + i * cs)?;
                }
            }
            GType::Matrix(m) => {
                let ms = layout_of(t, BlockLayout::Std140).map_err(layout_err)?.matrix_stride.unwrap_or(0);
                let cs = if m.d { 8 } else { 4 };
                let s = if m.d { ScalarKind::Double } else { ScalarKind::Float };
                for c in 0..m.c as i64 {
                    for r in 0..m.r as i64 {
                        self.put(&GType::Scalar(s), off + c * ms + r * cs)?;
                    }
                }
            }
            GType::Array(of, n) => {
                let st = layout_of(t, BlockLayout::Std140).map_err(layout_err)?.stride.unwrap_or(0);
                for i in 0..*n {
                    self.put(of, off + i * st)?;
                }
            }
            GType::Struct(s) => {
                let mut o = 0;
                for f in &s.fields {
                    let fl = layout_of(&f.ty, BlockLayout::Std140).map_err(layout_err)?;
                    o = round_up(o, fl.align);
                    self.put(&f.ty, off + o)?;
                    o += fl.size;
                }
            }
            _ => self.k += 1,
        }
        Ok(())
    }
}

/// `defaultInit` of the program layout: one entry per member with an initializer and storage.
pub fn default_init(members: &[DefaultMember]) -> Result<Vec<DefaultInit>, LinkError> {
    let mut out = Vec::new();
    for m in members {
        let Some(init) = &m.decl.init else { continue };
        if m.offset < 0 {
            continue;
        }
        let size = layout_of(&m.decl.ty, BlockLayout::Std140).map_err(layout_err)?.size;
        let mut w = Writer { init: &init.v, k: 0, buf: Buf { data: vec![0; size.max(4) as usize] } };
        w.put(&m.decl.ty, 0)?;
        w.buf.data.truncate(size.max(0) as usize);
        out.push(DefaultInit { offset: m.offset, data: w.buf.data });
    }
    Ok(out)
}
