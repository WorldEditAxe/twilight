//! Tokenizer and instruction tables of the ARB assembly parser. Ports `src/gl/arbprogram/parse-tables.ts`.

use super::parse_types::{ArbKind, ArbParseError};
use crate::jsnum;
use indexmap::IndexMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokKind {
    Id,
    Num,
    /// Punctuation.
    P,
    Eof,
}

/// A token; `pos` is the offset in UTF-16 code units (see `ArbParseError`).
#[derive(Clone, Debug)]
pub struct Tok {
    pub t: TokKind,
    pub s: String,
    pub pos: usize,
    pub v: f64,
    pub int: bool,
}

impl Tok {
    fn new(t: TokKind, s: String, pos: usize) -> Tok {
        Tok { t, s, pos, v: 0.0, int: false }
    }
}

fn is_digit(c: Option<u16>) -> bool {
    matches!(c, Some(0x30..=0x39))
}
fn is_id_start(c: u16) -> bool {
    matches!(c, 0x41..=0x5a | 0x61..=0x7a | 0x5f | 0x24)
}
fn is_id_char(c: u16) -> bool {
    is_id_start(c) || (0x30..=0x39).contains(&c)
}

/// `src` as UTF-16 code units (the TS string indices).
pub fn utf16(src: &str) -> Vec<u16> {
    src.encode_utf16().collect()
}

fn ascii(src: &[u16], a: usize, b: usize) -> String {
    src[a..b].iter().map(|&c| c as u8 as char).collect()
}

pub fn tokenize(src: &[u16], start: usize) -> Result<Vec<Tok>, ArbParseError> {
    let mut out: Vec<Tok> = Vec::new();
    let mut i = start;
    let n = src.len();
    let at = |j: usize| src.get(j).copied();
    while i < n {
        let c = src[i];
        if c == b'#' as u16 {
            while i < n && src[i] != 0x0a && src[i] != 0x0d {
                i += 1;
            }
            continue;
        }
        if matches!(c, 0x20 | 0x09 | 0x0a | 0x0d | 0x0c | 0x0b) {
            i += 1;
            continue;
        }
        if is_id_start(c) {
            let mut j = i + 1;
            while j < n && is_id_char(src[j]) {
                j += 1;
            }
            out.push(Tok::new(TokKind::Id, ascii(src, i, j), i));
            i = j;
            continue;
        }
        // Texture targets 1D / 2D / 3D are words.
        if (c == b'1' as u16 || c == b'2' as u16 || c == b'3' as u16)
            && at(i + 1) == Some(b'D' as u16)
            && !at(i + 2).is_some_and(is_id_char)
        {
            out.push(Tok::new(TokKind::Id, ascii(src, i, i + 2), i));
            i += 2;
            continue;
        }
        if is_digit(Some(c)) || (c == b'.' as u16 && is_digit(at(i + 1))) {
            let mut j = i;
            while is_digit(at(j)) {
                j += 1;
            }
            let mut is_float = false;
            // A '.' starts a fraction unless it begins the '..' range operator.
            if at(j) == Some(b'.' as u16) && at(j + 1) != Some(b'.' as u16) {
                is_float = true;
                j += 1;
                while is_digit(at(j)) {
                    j += 1;
                }
            }
            let e = at(j) == Some(b'e' as u16) || at(j) == Some(b'E' as u16);
            let sign = at(j + 1) == Some(b'+' as u16) || at(j + 1) == Some(b'-' as u16);
            if e && (is_digit(at(j + 1)) || (sign && is_digit(at(j + 2)))) {
                is_float = true;
                j += if sign { 2 } else { 1 };
                while is_digit(at(j)) {
                    j += 1;
                }
            }
            let s = ascii(src, i, j);
            let mut t = Tok::new(TokKind::Num, s.clone(), i);
            t.v = jsnum::number(&s);
            t.int = !is_float;
            out.push(t);
            i = j;
            continue;
        }
        if c == b'.' as u16 && at(i + 1) == Some(b'.' as u16) {
            out.push(Tok::new(TokKind::P, "..".into(), i));
            i += 2;
            continue;
        }
        if c < 128 && b";,.[]{}=-+|:()".contains(&(c as u8)) {
            out.push(Tok::new(TokKind::P, (c as u8 as char).to_string(), i));
            i += 1;
            continue;
        }
        return Err(ArbParseError::new(i, format!("unexpected character '{}'", String::from_utf16_lossy(&[c]))));
    }
    out.push(Tok::new(TokKind::Eof, String::new(), n));
    Ok(out)
}

// ---------------------------------------------------------------------------
// Instruction tables

/// Operand class of an instruction (the TS strings 'v', 'vv', ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpClass {
    V,
    VV,
    VVV,
    S,
    SS,
    Arl,
    Swz,
    Kil,
    Tex,
    Txd,
    Bra,
    Ret,
    Ara,
    Pusha,
    Popa,
    /// A name inherited from `Object.prototype` (`ops['constructor']` is not undefined in the TS): it takes part
    /// in no operand class.
    Proto,
}

pub type OpTable = IndexMap<&'static str, OpClass>;

use OpClass::*;

pub const VP_OPS: &[(&str, OpClass)] = &[
    ("ABS", V), ("ADD", VV), ("ARL", Arl), ("DP3", VV), ("DP4", VV), ("DPH", VV), ("DST", VV), ("EX2", S), ("EXP", S), ("FLR", V),
    ("FRC", V), ("LG2", S), ("LIT", V), ("LOG", S), ("MAD", VVV), ("MAX", VV), ("MIN", VV), ("MOV", V), ("MUL", VV), ("POW", SS),
    ("RCP", S), ("RSQ", S), ("SGE", VV), ("SLT", VV), ("SUB", VV), ("SWZ", Swz), ("XPD", VV),
];
pub const FP_OPS: &[(&str, OpClass)] = &[
    ("ABS", V), ("ADD", VV), ("CMP", VVV), ("COS", S), ("DP3", VV), ("DP4", VV), ("DPH", VV), ("DST", VV), ("EX2", S), ("FLR", V),
    ("FRC", V), ("KIL", Kil), ("LG2", S), ("LIT", V), ("LRP", VVV), ("MAD", VVV), ("MAX", VV), ("MIN", VV), ("MOV", V), ("MUL", VV),
    ("POW", SS), ("RCP", S), ("RSQ", S), ("SCS", S), ("SGE", VV), ("SIN", S), ("SLT", VV), ("SUB", VV), ("SWZ", Swz), ("TEX", Tex),
    ("TXB", Tex), ("TXP", Tex), ("XPD", VV),
];
/// Instructions added by OPTION NV_vertex_program2 (NV_vertex_program2_option) and NV_vertex_program3.
pub const VP2_OPS: &[(&str, OpClass)] = &[
    ("ARA", Ara), ("ARR", Arl), ("BRA", Bra), ("CAL", Bra), ("RET", Ret), ("COS", S), ("SIN", S), ("SEQ", VV), ("SFL", VV),
    ("SGT", VV), ("SLE", VV), ("SNE", VV), ("STR", VV), ("SSG", V), ("RCC", S),
];
pub const VP3_OPS: &[(&str, OpClass)] = &[("TEX", Tex), ("TXB", Tex), ("TXL", Tex), ("TXP", Tex), ("PUSHA", Pusha), ("POPA", Popa)];
/// Instructions added by OPTION NV_fragment_program (NV_fragment_program_option).
pub const FPNV_OPS: &[(&str, OpClass)] = &[
    ("DDX", V), ("DDY", V), ("PK2H", V), ("PK2US", V), ("PK4B", V), ("PK4UB", V), ("RFL", VV), ("SEQ", VV), ("SFL", VV), ("SGT", VV),
    ("SLE", VV), ("SNE", VV), ("STR", VV), ("UP2H", S), ("UP2US", S), ("UP4B", S), ("UP4UB", S), ("X2D", VVV), ("TXD", Txd),
];

/// Builds an operation table from the given lists (JS object spread: later entries override earlier values).
pub fn merge_ops(lists: &[&[(&'static str, OpClass)]]) -> OpTable {
    let mut m = OpTable::new();
    for l in lists {
        for &(k, v) in l.iter() {
            m.insert(k, v);
        }
    }
    m
}

pub const CC_TESTS: [&str; 8] = ["EQ", "GE", "GT", "LE", "LT", "NE", "TR", "FL"];

/// NV_vertex_program2 limits: call / address stack depth, clip distances, executed instructions.
pub struct NvLimits {
    pub stack_depth: usize,
    pub max_clip_distances: usize,
    pub max_exec_instructions: usize,
}
pub const NV_LIMITS: NvLimits = NvLimits { stack_depth: 8, max_clip_distances: 8, max_exec_instructions: 65536 };

pub fn keywords(kind: ArbKind) -> &'static [&'static str] {
    match kind {
        ArbKind::Vp => &["ATTRIB", "PARAM", "TEMP", "ADDRESS", "OUTPUT", "ALIAS", "OPTION", "END", "vertex", "program", "state", "result"],
        ArbKind::Fp => &[
            "ATTRIB", "PARAM", "TEMP", "OUTPUT", "ALIAS", "OPTION", "END", "fragment", "program", "state", "result", "texture", "CUBE", "RECT",
            "SHADOW1D", "SHADOW2D", "SHADOWRECT",
        ],
    }
}

pub fn options(kind: ArbKind) -> &'static [&'static str] {
    match kind {
        ArbKind::Vp => &["ARB_position_invariant", "NV_vertex_program2", "NV_vertex_program3", "ARB_fragment_program_shadow"],
        ArbKind::Fp => &[
            "ARB_fog_exp", "ARB_fog_exp2", "ARB_fog_linear", "ARB_precision_hint_fastest", "ARB_precision_hint_nicest",
            "ARB_fragment_program_shadow", "ARB_draw_buffers", "ATI_draw_buffers", "ARB_fragment_coord_origin_upper_left",
            "ARB_fragment_coord_pixel_center_integer", "NV_fragment_program",
        ],
    }
}

/// Conventional vertex attributes and the generic attribute each may alias (ARB_vertex_program table X.2.2).
pub fn aliased_generic(name: &str) -> Option<usize> {
    Some(match name {
        "position" => 0,
        "weight" => 1,
        "normal" => 2,
        "color.primary" => 3,
        "color.secondary" => 4,
        "fogcoord" => 5,
        "matrixindex" => 7,
        _ => return None,
    })
}

/// Properties every JS object inherits from `Object.prototype` (what `ops[name] !== undefined` sees).
pub const OBJECT_PROTO_NAMES: [&str; 12] = [
    "constructor", "__defineGetter__", "__defineSetter__", "hasOwnProperty", "__lookupGetter__", "__lookupSetter__", "isPrototypeOf",
    "propertyIsEnumerable", "toString", "valueOf", "__proto__", "toLocaleString",
];
