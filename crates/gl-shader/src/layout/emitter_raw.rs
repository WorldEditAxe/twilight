//! Layout: raw (word-stored) block values of the LayoutEmitter (second part of `src/glsl/layout/emitter.ts`).

use super::emitter::LayoutEmitter;
use super::rep::*;
use crate::names::wgsl_field_name;
use crate::types::*;
use crate::{CompileError, Result};

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(CompileError::internal(msg))
}

impl LayoutEmitter {
    /// Index of the word holding byte `add` of a raw value.
    fn raw_word(rep: &RawRep, add: i64) -> String {
        let o = rep.off + add;
        match &rep.dyn_ {
            Some(d) => format!("(({d} + {o}u) >> 2u)"),
            None => format!("{}u", o >> 2),
        }
    }

    /// The value of type t at byte `add` of a raw value (words: the array<u32> reference).
    pub(crate) fn raw_load_at(&self, w: &str, rep: &RawRep, t: &GType, add: i64, cs: Option<i64>) -> Result<String> {
        let ww = |a: i64| format!("{w}[{}]", Self::raw_word(rep, a));
        let lt = |x: &GType| layout_of(x, rep.layout);
        match t {
            GType::Scalar(s) => Ok(match s {
                ScalarKind::Float => format!("bitcast<f32>({})", ww(add)),
                ScalarKind::Int => format!("bitcast<i32>({})", ww(add)),
                ScalarKind::Uint => ww(add),
                ScalarKind::Bool => format!("({} != 0u)", ww(add)),
                ScalarKind::Float16 => match &rep.dyn_ {
                    None => format!("unpack2x16float({}).{}", ww(add), if (rep.off + add) % 4 != 0 { 'y' } else { 'x' }),
                    Some(d) => format!("unpack2x16float({} >> ((({d} + {}u) & 2u) * 8u)).x", ww(add), rep.off + add),
                },
                _ => format!("vec2<u32>({}, {})", ww(add), ww(add + 4)),
            }),
            GType::Vector(s, n) => {
                let c = match cs {
                    Some(c) => c,
                    None => lt(&GType::Scalar(*s))?.size,
                };
                let sc = GType::Scalar(*s);
                let mut parts = Vec::new();
                for i in 0..*n as i64 {
                    parts.push(self.raw_load_at(w, rep, &sc, add + i * c, None)?);
                }
                Ok(format!("{}({})", self.nat_type(t)?, parts.join(", ")))
            }
            GType::Matrix(m) => {
                let ms = lt(t)?.matrix_stride.unwrap_or(0);
                let s = scalar_of_matrix(m);
                let col = GType::Vector(s, m.r);
                let mut cols = Vec::new();
                for i in 0..m.c as i64 {
                    cols.push(if m.row_major {
                        self.raw_load_at(w, rep, &col, add + i * lt(&GType::Scalar(s))?.size, Some(ms))?
                    } else {
                        self.raw_load_at(w, rep, &col, add + i * ms, None)?
                    });
                }
                Ok(format!("{}({})", self.nat_type(t)?, cols.join(", ")))
            }
            GType::Array(of, n) => {
                if *n < 0 {
                    return err("cannot load a runtime-sized array as a value");
                }
                if *n > 256 {
                    return err("cannot load an array of more than 256 elements of this block as a value");
                }
                let st = lt(t)?.stride.unwrap_or(0);
                let mut parts = Vec::new();
                for i in 0..*n {
                    parts.push(self.raw_load_at(w, rep, of, add + i * st, None)?);
                }
                Ok(format!("{}({})", self.nat_type(t)?, parts.join(", ")))
            }
            GType::Struct(s) => {
                let offsets = struct_offsets(s, rep.layout)?.offsets;
                let mut parts = Vec::new();
                for (i, f) in s.fields.iter().enumerate() {
                    parts.push(self.raw_load_at(w, rep, &f.ty, add + offsets[i], None)?);
                }
                Ok(format!("{}({})", self.nat_type(t)?, parts.join(", ")))
            }
            _ => err(format!("type {} cannot be stored in a block", type_name(t))),
        }
    }

    /// Statements storing the value v (a re-evaluable expression) of type t at byte `add` of a raw value.
    fn raw_stores_at(&self, w: &str, rep: &RawRep, t: &GType, add: i64, v: &str, out: &mut Vec<String>, cs: Option<i64>) -> Result<()> {
        let ww = |a: i64| format!("{w}[{}]", Self::raw_word(rep, a));
        let lt = |x: &GType| layout_of(x, rep.layout);
        match t {
            GType::Scalar(s) => {
                match s {
                    ScalarKind::Float | ScalarKind::Int => out.push(format!("{} = bitcast<u32>({v});", ww(add))),
                    ScalarKind::Uint => out.push(format!("{} = {v};", ww(add))),
                    ScalarKind::Bool => out.push(format!("{} = select(0u, 1u, {v});", ww(add))),
                    ScalarKind::Float16 => {
                        // Read-modify-write of the word shared with the neighboring half.
                        let bits = format!("(pack2x16float(vec2<f32>(f32({v}), 0.0f)) & 0xffffu)");
                        let sh = match &rep.dyn_ {
                            Some(d) => format!("((({d} + {}u) & 2u) * 8u)", rep.off + add),
                            None => format!("{}u", ((rep.off + add) % 4) * 8),
                        };
                        out.push(format!("{} = ({} & ~(0xffffu << {sh})) | ({bits} << {sh});", ww(add), ww(add)));
                    }
                    _ => {
                        out.push(format!("{} = ({v}).x;", ww(add)));
                        out.push(format!("{} = ({v}).y;", ww(add + 4)));
                    }
                }
                Ok(())
            }
            GType::Vector(s, n) => {
                let c = match cs {
                    Some(c) => c,
                    None => lt(&GType::Scalar(*s))?.size,
                };
                for i in 0..*n as i64 {
                    self.raw_stores_at(w, rep, &GType::Scalar(*s), add + i * c, &format!("{v}[{i}]"), out, None)?;
                }
                Ok(())
            }
            GType::Matrix(m) => {
                let ms = lt(t)?.matrix_stride.unwrap_or(0);
                let s = scalar_of_matrix(m);
                let col = GType::Vector(s, m.r);
                for i in 0..m.c as i64 {
                    if m.row_major {
                        self.raw_stores_at(w, rep, &col, add + i * lt(&GType::Scalar(s))?.size, &format!("{v}[{i}]"), out, Some(ms))?;
                    } else {
                        self.raw_stores_at(w, rep, &col, add + i * ms, &format!("{v}[{i}]"), out, None)?;
                    }
                }
                Ok(())
            }
            GType::Array(of, n) => {
                if *n < 0 {
                    return err("cannot store a runtime-sized array");
                }
                if *n > 256 {
                    return err("cannot store an array of more than 256 elements of this block as a value");
                }
                let st = lt(t)?.stride.unwrap_or(0);
                for i in 0..*n {
                    self.raw_stores_at(w, rep, of, add + i * st, &format!("{v}[{i}]"), out, None)?;
                }
                Ok(())
            }
            GType::Struct(s) => {
                let offsets = struct_offsets(s, rep.layout)?.offsets;
                for (i, f) in s.fields.iter().enumerate() {
                    self.raw_stores_at(w, rep, &f.ty, add + offsets[i], &format!("{v}.{}", wgsl_field_name(&f.name)), out, None)?;
                }
                Ok(())
            }
            _ => err(format!("type {} cannot be stored in a block", type_name(t))),
        }
    }

    /// Statements storing v (re-evaluable) into a raw value (code: see the raw representation).
    pub fn raw_stores(&self, code: &str, rep: &RawRep, v: &str) -> Result<Vec<String>> {
        let mut out = Vec::new();
        let w = if rep.wrap { format!("{code}._w_raw") } else { code.to_string() };
        self.raw_stores_at(&w, rep, &rep.t, 0, v, &mut out, rep.cs)?;
        Ok(out)
    }

    /// Words of a raw value and the u32 byte offset of its start: `(words, byte)`.
    pub fn raw_base(&self, code: &str, rep: &RawRep) -> (String, String) {
        (
            if rep.wrap { format!("{code}._w_raw") } else { code.to_string() },
            match &rep.dyn_ {
                Some(d) => format!("({d} + {}u)", rep.off),
                None => format!("{}u", rep.off),
            },
        )
    }

}
