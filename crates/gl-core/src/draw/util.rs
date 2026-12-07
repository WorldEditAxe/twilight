//! Helpers shared by the draw path. Port of `src/gl/draw/util.ts` (the constants `INDIRECT_DEFAULT_*`,
//! `ADJACENCY_MODES`, `LEGACY_MODES` and `lowBits` are in `types.rs`).

use std::collections::{BTreeMap, BTreeSet};

use gl_shader::linker::{FragOutputInfo, OutputCast};
use gl_shader::types::{GType, ScalarKind};
use gpu::TextureFormat;

use super::types::ColorKind;
use crate::framebuffers::DepthTarget;

/// The parts joined into one string (a key), allocated once at its length.
pub fn concat(parts: &[&str]) -> String {
    let mut s = String::with_capacity(parts.iter().map(|p| p.len()).sum());
    for p in parts {
        s.push_str(p);
    }
    s
}

/// Appends the decimal digits of `n` (a key part: no formatting machinery).
pub fn push_uint(out: &mut String, mut n: u64) {
    let mut digits = [0u8; 20];
    let mut i = digits.len();
    loop {
        i -= 1;
        digits[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    for &d in &digits[i..] {
        out.push(char::from(d));
    }
}

/// Appends the decimal text of `v`.
pub fn push_int(out: &mut String, v: i64) {
    if v < 0 {
        out.push('-');
    }
    push_uint(out, v.unsigned_abs());
}

/// The distinct program names of a draw in ascending order (a draw has at most six stages: no allocation).
pub struct SortedProgs {
    len: usize,
    names: [u32; 8],
}

pub fn sorted_progs(progs: &[u32]) -> SortedProgs {
    let mut s = SortedProgs { len: 0, names: [0; 8] };
    for &p in progs {
        let at = s.names[..s.len].partition_point(|&x| x < p);
        if at < s.len && s.names[at] == p {
            continue;
        }
        assert!(s.len < s.names.len(), "a draw names more than eight programs");
        s.names.copy_within(at..s.len, at + 1);
        s.names[at] = p;
        s.len += 1;
    }
    s
}

impl std::ops::Deref for SortedProgs {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.names[..self.len]
    }
}

impl<'a> IntoIterator for &'a SortedProgs {
    type Item = &'a u32;
    type IntoIter = std::slice::Iter<'a, u32>;
    fn into_iter(self) -> Self::IntoIter {
        self.names[..self.len].iter()
    }
}

/// The target provides a GL depth buffer (TS `dsDepth`).
pub fn ds_depth(d: Option<&DepthTarget>) -> bool {
    d.is_some_and(|d| d.format.has_depth() && d.depth)
}

/// The target provides a GL stencil buffer (TS `dsStencil`).
pub fn ds_stencil(d: Option<&DepthTarget>) -> bool {
    d.is_some_and(|d| d.format.has_stencil() && d.stencil)
}

/// The scalar kind of a color format (TS `formatKind`).
pub fn format_kind(f: TextureFormat) -> ColorKind {
    use gpu::FormatKind;
    match f.kind() {
        FormatKind::Sint => ColorKind::Sint,
        FormatKind::Uint => ColorKind::Uint,
        _ => ColorKind::Float,
    }
}

/// Color kind written at each fragment output location (an output array covers consecutive locations); runs under
/// the share lock (the output types hold `Rc`s) (TS `fragOutputKinds`).
pub fn frag_output_kinds(outs: &[FragOutputInfo], into: &mut BTreeMap<i64, ColorKind>) {
    for o in outs {
        if o.broadcast {
            for j in 0..8 {
                into.insert(j, ColorKind::Float);
            }
            continue;
        }
        let (n, elem) = match &o.ty {
            GType::Array(of, n) => ((*n).max(1), of.as_ref()),
            t => (1, t),
        };
        let sk = match elem {
            GType::Scalar(k) | GType::Vector(k, _) => Some(*k),
            GType::Matrix(_) => Some(ScalarKind::Float),
            _ => None,
        };
        let kind = match sk {
            Some(ScalarKind::Int) => ColorKind::Sint,
            Some(ScalarKind::Uint) => ColorKind::Uint,
            _ => ColorKind::Float,
        };
        for j in 0..n {
            into.insert(o.location + j, kind);
        }
    }
}

/// Color attachments the fragment shader writes: those whose kind matches the output's. Signed / unsigned integer
/// mismatches (undefined in GL; drivers write the bits) are written with the output's bits reinterpreted
/// (`output_cast`: location -> WGSL scalar type of the attachment) (TS `colorTargetsOf`).
pub fn color_targets_of(color_formats: &[Option<TextureFormat>], out_kinds: &BTreeMap<i64, ColorKind>) -> (BTreeSet<i64>, Option<BTreeMap<i64, OutputCast>>) {
    let mut targets = BTreeSet::new();
    let mut cast: Option<BTreeMap<i64, OutputCast>> = None;
    for (i, f) in color_formats.iter().enumerate() {
        let Some(f) = f else { continue };
        let k = format_kind(*f);
        let o = out_kinds.get(&(i as i64)).copied();
        if o == Some(k) {
            targets.insert(i as i64);
        } else if matches!(o, Some(ColorKind::Sint | ColorKind::Uint)) && matches!(k, ColorKind::Sint | ColorKind::Uint) {
            targets.insert(i as i64);
            cast.get_or_insert_with(BTreeMap::new).insert(i as i64, if k == ColorKind::Sint { OutputCast::I32 } else { OutputCast::U32 });
        }
    }
    (targets, cast)
}

/// The sample count mask of the low `n` bits as the signed 32-bit value the TS `lowBits` returns.
pub fn low_bits_i32(n: u32) -> i32 {
    super::types::low_bits(n) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_targets_match_kinds_and_cast_integers() {
        let mut kinds = BTreeMap::new();
        kinds.insert(0, ColorKind::Float);
        kinds.insert(1, ColorKind::Uint);
        kinds.insert(2, ColorKind::Float);
        let formats = [Some(TextureFormat::Rgba8Unorm), Some(TextureFormat::Rgba8Sint), Some(TextureFormat::Rgba8Uint), None];
        let (t, cast) = color_targets_of(&formats, &kinds);
        assert_eq!(t.into_iter().collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(cast.unwrap().get(&1), Some(&OutputCast::I32));
    }
}
