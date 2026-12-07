//! The OCP microscaling formats (SPV_EXT_ocp_microscaling_types): FP4 E2M1, FP6 E2M3 and E3M2, FP8 E8M0 and MXINT8. A shader
//! does no arithmetic on them (it may move them, store the 8-bit ones, and convert them to a larger float, or cut the 4 and
//! 6-bit ones out of an integer with `OpBitcastExtractEXT`), so a value is kept as the unsigned integer that holds its bits
//! (`parse.rs` makes the type one), and `OpFConvert` decodes the bits.
use crate::spirv::spirv::Instruction;
use crate::types::ScalarKind;

use super::base::SpirvFrontend;
use super::ir::*;

/// OpTypeFloat's FPEncoding of Float6E2M3EXT, Float6E3M2EXT, Float4E2M1EXT, Float8UnsignedE8M0EXT and MXInt8EXT.
pub(crate) const FP_E2M3: u32 = 4223;
pub(crate) const FP_E3M2: u32 = 4224;
pub(crate) const FP_E2M1: u32 = 4225;
pub(crate) const FP_E8M0: u32 = 4226;
pub(crate) const FP_MXINT8: u32 = 4227;

pub(crate) fn is_mx_encoding(enc: u32) -> bool {
    (FP_E2M3..=FP_MXINT8).contains(&enc)
}

/// The decoding of a format: the function that makes the `f32` of its bits.
fn decoder(enc: u32) -> (&'static str, &'static str) {
    match enc {
        FP_E2M3 => (
            "spvMxE2M3",
            "fn spvMxE2M3(x: u32) -> f32 {
  let b = x & 0x3fu;
  let e = (b >> 3u) & 3u;
  let m = b & 7u;
  let r = select(f32(m) * 0.125, bitcast<f32>((e + 126u) << 23u) * (1.0 + f32(m) * 0.125), e != 0u);
  return select(r, -r, (b & 0x20u) != 0u);
}",
        ),
        FP_E3M2 => (
            "spvMxE3M2",
            "fn spvMxE3M2(x: u32) -> f32 {
  let b = x & 0x3fu;
  let e = (b >> 2u) & 7u;
  let m = b & 3u;
  let r = select(f32(m) * 0.0625, bitcast<f32>((e + 124u) << 23u) * (1.0 + f32(m) * 0.25), e != 0u);
  return select(r, -r, (b & 0x20u) != 0u);
}",
        ),
        FP_E2M1 => (
            "spvMxE2M1",
            "fn spvMxE2M1(x: u32) -> f32 {
  let b = x & 0xfu;
  let e = (b >> 1u) & 3u;
  let m = b & 1u;
  let r = select(f32(m) * 0.5, bitcast<f32>((e + 126u) << 23u) * (1.0 + f32(m) * 0.5), e != 0u);
  return select(r, -r, (b & 8u) != 0u);
}",
        ),
        // 2^(bits - 127); the all-ones pattern is the NaN. The exponent field of the zero pattern is the denormal 2^-127.
        FP_E8M0 => (
            "spvMxE8M0",
            "fn spvMxE8M0(x: u32) -> f32 {
  let b = x & 0xffu;
  return bitcast<f32>(select(select(b << 23u, 0x400000u, b == 0u), (b << 23u) | 0x7fc00000u, b == 255u));
}",
        ),
        // A two's complement byte with 6 bits of fraction (the pattern 0x80 is undefined: -2 here).
        _ => (
            "spvMxInt8",
            "fn spvMxInt8(x: u32) -> f32 {
  return f32(bitcast<i32>((x & 0xffu) << 24u) >> 24u) * 0.015625;
}",
        ),
    }
}

impl SpirvFrontend {
    /// The encoding of the microscaling format a type is (or the components of a vector of it are).
    pub(crate) fn mx_encoding(&self, ty: u32) -> Option<u32> {
        match self.types.get(&ty)? {
            SType::Vector { comp, .. } => self.mx.get(comp).copied(),
            _ => self.mx.get(&ty).copied(),
        }
    }

    /// The decoding function of `enc` and its vector wrappers (pushed once).
    fn ensure_mx_helpers(&mut self, enc: u32) -> &'static str {
        let (name, code) = decoder(enc);
        if self.struct_done.insert(name.into()) {
            self.struct_defs.push(code.to_string());
            for n in 2..=4 {
                let parts: Vec<String> = (0..n).map(|i| format!("{name}(v[{i}])")).collect();
                self.struct_defs.push(format!("fn {name}v{n}(v: vec{n}<u32>) -> vec{n}<f32> {{ return vec{n}<f32>({}); }}", parts.join(", ")));
            }
        }
        name
    }

    /// The `f32` (or vector of them) the value `id` converts to, when it is of a microscaling format.
    pub(crate) fn mx_decode(&mut self, id: u32) -> R<Option<String>> {
        let ty = self.type_of(id)?;
        let Some(enc) = self.mx_encoding(ty) else { return Ok(None) };
        let name = self.ensure_mx_helpers(enc);
        let code = self.as_kind(id, ScalarKind::Uint)?;
        Ok(Some(match self.comp_count(ty)? {
            n if n > 1 => format!("{name}v{n}({code})"),
            _ => format!("{name}({code})"),
        }))
    }

    /// What a type is made of for a bitcast: the width in bits and signedness of its integer (or microscaling) components, and how
    /// many it has, for a scalar, a vector, or the array a long vector became.
    fn bit_parts(&self, ty: u32) -> Option<(u32, bool, i64)> {
        let int = |t: u32| match self.types.get(&t) {
            Some(SType::Int { width, signed }) if *width <= 32 => Some((*width, *signed)),
            _ => None,
        };
        match self.types.get(&ty)? {
            SType::Vector { comp, n } => int(*comp).map(|(w, s)| (w, s, *n)),
            SType::Array { elem, len } => int(*elem).map(|(w, s)| (w, s, *len)),
            _ => int(ty).map(|(w, s)| (w, s, 1)),
        }
    }

    /// `OpBitcast` between two types of the same size when one is made of 4 or 6-bit microscaling values (the 8-bit ones are bytes,
    /// as the other bitcasts have it): the bits are the same, the first component the lowest, so each component of the result takes
    /// its bits from the components of the operand that hold them.
    pub(crate) fn mx_bitcast(&mut self, a: &str, src: u32, rt: u32) -> R<Option<String>> {
        let (Some((sw, signed_in, sn)), Some((rw, signed_out, rn))) = (self.bit_parts(src), self.bit_parts(rt)) else { return Ok(None) };
        if !matches!(sw, 4 | 6) && !matches!(rw, 4 | 6) {
            return Ok(None);
        }
        if i64::from(sw) * sn != i64::from(rw) * rn {
            return fail("a bitcast between types of different sizes");
        }
        let mask = |bits: u32| if bits >= 32 { "0xffffffffu".to_string() } else { format!("0x{:x}u", (1u32 << bits) - 1) };
        let whole = self.tr.fresh("mb");
        self.emit(&format!("let {whole} = {a};"));
        let single = matches!(self.types.get(&src), Some(SType::Int { .. }));
        // (The bits of each component of the operand, in a word.)
        let mut words = Vec::new();
        for j in 0..sn {
            let c = if single { whole.clone() } else { format!("{whole}[{j}]") };
            let bits = match (signed_in, sw) {
                (false, 32) => c,
                (true, 32) => format!("bitcast<u32>({c})"),
                (false, w) => format!("({c} & {})", mask(w)),
                (true, w) => format!("(bitcast<u32>({c}) & {})", mask(w)),
            };
            let word = self.tr.fresh("mb");
            self.emit(&format!("let {word} = {bits};"));
            words.push(word);
        }
        let mut parts = Vec::new();
        for k in 0..rn {
            let (lo, hi) = (k * i64::from(rw), (k + 1) * i64::from(rw));
            let mut pieces = Vec::new();
            for (j, word) in words.iter().enumerate() {
                let (first, end) = (j as i64 * i64::from(sw), (j as i64 + 1) * i64::from(sw));
                let (from, to) = (lo.max(first), hi.min(end));
                if from >= to {
                    continue;
                }
                let (len, at, put) = ((to - from) as u32, (from - first) as u32, (from - lo) as u32);
                let mut p = word.clone();
                if at > 0 {
                    p = format!("({p} >> {at}u)");
                }
                if len < sw {
                    p = format!("({p} & {})", mask(len));
                }
                if put > 0 {
                    p = format!("({p} << {put}u)");
                }
                pieces.push(p);
            }
            let bits = pieces.join(" | ");
            parts.push(match (signed_out, rw) {
                (false, _) => format!("({bits})"),
                (true, 32) => format!("bitcast<i32>({bits})"),
                (true, w) => format!("(bitcast<i32>(({bits}) << {}u) >> {}u)", 32 - w, 32 - w),
            });
        }
        if matches!(self.types.get(&rt), Some(SType::Int { .. })) {
            return Ok(Some(parts.remove(0)));
        }
        Ok(Some(format!("{}({})", self.wt(rt)?, parts.join(", "))))
    }

    /// `OpBitcastExtractEXT`: the bits `offset ..` of the base, as many as the result's components have, per component.
    pub(crate) fn emit_bitcast_extract(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let n = self.comp_count(rt)?;
        let bits = match self.t(rt)? {
            SType::Vector { comp, .. } => self.t(comp)?,
            t => t,
        };
        let (SType::Int { width, .. } | SType::Float { width }) = bits else { return fail("OpBitcastExtractEXT of a type that is not numeric") };
        if !(1..32).contains(&width) {
            return fail("OpBitcastExtractEXT result wider than 31 bits");
        }
        let mask = (1u32 << width) - 1;
        let base = self.type_of(w[2])?;
        let offset = self.as_kind(w[3], ScalarKind::Uint)?;
        let (o, u) = (self.tr.fresh("bx"), if n > 1 { format!("vec{n}<u32>") } else { "u32".to_string() });
        let code = if self.is_int64(base) {
            if n > 1 {
                return fail("OpBitcastExtractEXT of a vector of 64-bit integers");
            }
            // (The pair of words low, high: the field may straddle them.)
            let b = self.operand_code(w[2])?;
            let v = self.tr.fresh("bx");
            self.emit(&format!("let {v} = {b};"));
            self.emit(&format!("let {o} = {offset};"));
            format!(
                "(select((({v}.x >> ({o} & 31u)) | select(0u, {v}.y << (32u - ({o} & 31u)), ({o} & 31u) != 0u)), ({v}.y >> ({o} & 31u)), {o} >= 32u) & {mask}u)"
            )
        } else {
            let b = self.as_kind(w[2], ScalarKind::Uint)?;
            self.emit(&format!("let {o} = {offset};"));
            format!("(({b} >> {u}({o})) & {u}({mask}u))")
        };
        self.def(id, rt, &code)
    }
}
