//! Program binaries (glGetProgramBinary / glProgramBinary) in an implementation-specific format.
//!
//! Ports `src/gl/program-binary.ts`. WebGPU has no binary pipeline cache we could expose, so the "binary" is a
//! self-describing snapshot of everything needed to re-link the program: the source of every linked stage plus the
//! link-time state (attribute and fragment data bindings, transform feedback varyings and mode, separable flag).
//! glProgramBinary recompiles and relinks it. The encoding is the TS one: a text header and JSON (a tiny reader and
//! writer below; the decoder never panics and bounds its nesting).

use super::{ProgramBinarySnapshot, SnapshotShader};

const MAGIC: &str = "W2OGLPB\n";
const VERSION: f64 = 1.0;
/// Nesting limit of the JSON reader (the format nests 5 levels).
const MAX_DEPTH: usize = 32;

/// A parsed JSON value.
#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(o) => o.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
}

// -- writer ---------------------------------------------------------------------------------------------------------

/// `JSON.stringify` of a string.
fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_list<T>(out: &mut String, items: &[T], mut each: impl FnMut(&mut String, &T)) {
    out.push('[');
    for (i, x) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        each(out, x);
    }
    out.push(']');
}

/// The binary of a link snapshot (TS `encodeProgramBinary`).
pub fn encode_program_binary(s: &ProgramBinarySnapshot) -> Vec<u8> {
    let mut o = String::from(MAGIC);
    o.push_str("{\"v\":1,\"shaders\":");
    write_list(&mut o, &s.shaders, |o, sh| {
        o.push_str(&format!("{{\"type\":{},\"source\":", sh.ty));
        write_str(o, &sh.source);
        if let Some((words, entry, spec)) = &sh.spirv {
            o.push_str(",\"spirv\":{\"words\":");
            write_list(o, words, |o, w| o.push_str(&w.to_string()));
            o.push_str(",\"entry\":");
            write_str(o, entry);
            o.push_str(",\"spec\":");
            write_list(o, spec, |o, (a, b)| o.push_str(&format!("[{a},{b}]")));
            o.push('}');
        }
        o.push('}');
    });
    o.push_str(",\"attribBindings\":");
    write_list(&mut o, &s.attrib_bindings, |o, (n, l)| {
        o.push('[');
        write_str(o, n);
        o.push_str(&format!(",{l}]"));
    });
    o.push_str(",\"fragDataBindings\":");
    write_list(&mut o, &s.frag_data_bindings, |o, (n, l, i)| {
        o.push('[');
        write_str(o, n);
        o.push_str(&format!(",{l},{i}]"));
    });
    o.push_str(",\"tfVaryings\":");
    write_list(&mut o, &s.tf_varyings, |o, n| write_str(o, n));
    o.push_str(&format!(",\"tfMode\":{},\"separable\":{}}}", s.tf_mode, s.separable));
    o.into_bytes()
}

// -- reader ---------------------------------------------------------------------------------------------------------

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn eat(&mut self, c: u8) -> Option<()> {
        (self.b.get(self.i) == Some(&c)).then(|| self.i += 1)
    }

    fn lit(&mut self, s: &str) -> Option<()> {
        self.b[self.i..].starts_with(s.as_bytes()).then(|| self.i += s.len())
    }

    fn value(&mut self, depth: usize) -> Option<Json> {
        if depth > MAX_DEPTH {
            return None;
        }
        self.ws();
        let v = match *self.b.get(self.i)? {
            b'{' => {
                self.i += 1;
                let mut o = Vec::new();
                self.ws();
                if self.eat(b'}').is_none() {
                    loop {
                        self.ws();
                        let k = self.string()?;
                        self.ws();
                        self.eat(b':')?;
                        o.push((k, self.value(depth + 1)?));
                        self.ws();
                        if self.eat(b',').is_some() {
                            continue;
                        }
                        self.eat(b'}')?;
                        break;
                    }
                }
                Json::Obj(o)
            }
            b'[' => {
                self.i += 1;
                let mut a = Vec::new();
                self.ws();
                if self.eat(b']').is_none() {
                    loop {
                        a.push(self.value(depth + 1)?);
                        self.ws();
                        if self.eat(b',').is_some() {
                            continue;
                        }
                        self.eat(b']')?;
                        break;
                    }
                }
                Json::Arr(a)
            }
            b'"' => Json::Str(self.string()?),
            b't' => {
                self.lit("true")?;
                Json::Bool(true)
            }
            b'f' => {
                self.lit("false")?;
                Json::Bool(false)
            }
            b'n' => {
                self.lit("null")?;
                Json::Null
            }
            _ => Json::Num(self.number()?),
        };
        Some(v)
    }

    fn number(&mut self) -> Option<f64> {
        let s = self.i;
        self.eat(b'-');
        let digits = |p: &mut Self| {
            let d = p.i;
            while p.i < p.b.len() && p.b[p.i].is_ascii_digit() {
                p.i += 1;
            }
            p.i > d
        };
        if !digits(self) {
            return None;
        }
        if self.eat(b'.').is_some() && !digits(self) {
            return None;
        }
        if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if !digits(self) {
                return None;
            }
        }
        std::str::from_utf8(&self.b[s..self.i]).ok()?.parse().ok()
    }

    fn hex4(&mut self) -> Option<u32> {
        let h = self.b.get(self.i..self.i + 4)?;
        self.i += 4;
        u32::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok()
    }

    fn string(&mut self) -> Option<String> {
        self.eat(b'"')?;
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = *self.b.get(self.i)?;
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = *self.b.get(self.i)?;
                    self.i += 1;
                    let ch = match e {
                        b'"' => '"',
                        b'\\' => '\\',
                        b'/' => '/',
                        b'b' => '\u{8}',
                        b'f' => '\u{c}',
                        b'n' => '\n',
                        b'r' => '\r',
                        b't' => '\t',
                        b'u' => {
                            let mut u = self.hex4()?;
                            if (0xd800..0xdc00).contains(&u) && self.b[self.i..].starts_with(b"\\u") {
                                let save = self.i;
                                self.i += 2;
                                match self.hex4() {
                                    Some(lo) if (0xdc00..0xe000).contains(&lo) => u = 0x10000 + ((u - 0xd800) << 10) + (lo - 0xdc00),
                                    _ => self.i = save,
                                }
                            }
                            char::from_u32(u).unwrap_or('\u{fffd}')
                        }
                        _ => return None,
                    };
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
                c if c < 0x20 => return None,
                c => out.push(c),
            }
        }
        String::from_utf8(out).ok()
    }
}

fn num(x: &Json) -> Option<f64> {
    match x {
        Json::Num(n) if n.is_finite() => Some(*n),
        _ => None,
    }
}

fn string(x: &Json) -> Option<&str> {
    match x {
        Json::Str(s) => Some(s),
        _ => None,
    }
}

fn arr(x: &Json) -> Option<&[Json]> {
    match x {
        Json::Arr(a) => Some(a),
        _ => None,
    }
}

fn spirv_of(x: &Json) -> Option<(Vec<u32>, String, Vec<(u32, u32)>)> {
    let words = arr(x.get("words")?)?.iter().map(|w| num(w).map(|n| n as u32)).collect::<Option<Vec<_>>>()?;
    let entry = string(x.get("entry")?)?.to_string();
    let spec = arr(x.get("spec")?)?
        .iter()
        .map(|e| {
            let e = arr(e)?;
            Some((num(e.first()?)? as u32, num(e.get(1)?)? as u32))
        })
        .collect::<Option<Vec<_>>>()?;
    Some((words, entry, spec))
}

fn snapshot_of(o: &Json) -> Option<ProgramBinarySnapshot> {
    if !matches!(o, Json::Obj(_)) || num(o.get("v")?)? != VERSION {
        return None;
    }
    let shaders = arr(o.get("shaders")?)?;
    if shaders.is_empty() {
        return None;
    }
    let shaders = shaders
        .iter()
        .map(|s| {
            let ty = num(s.get("type")?)? as u32;
            let source = string(s.get("source")?)?.to_string();
            let spirv = match s.get("spirv") {
                None => None,
                Some(x) => Some(spirv_of(x)?),
            };
            Some(SnapshotShader { ty, source, spirv })
        })
        .collect::<Option<Vec<_>>>()?;
    let attrib_bindings = arr(o.get("attribBindings")?)?
        .iter()
        .map(|x| {
            let x = arr(x)?;
            Some((string(x.first()?)?.to_string(), num(x.get(1)?)? as u32))
        })
        .collect::<Option<Vec<_>>>()?;
    let frag_data_bindings = arr(o.get("fragDataBindings")?)?
        .iter()
        .map(|x| {
            let x = arr(x)?;
            Some((string(x.first()?)?.to_string(), num(x.get(1)?)? as u32, num(x.get(2)?)? as u32))
        })
        .collect::<Option<Vec<_>>>()?;
    let tf_varyings = arr(o.get("tfVaryings")?)?.iter().map(|x| string(x).map(str::to_string)).collect::<Option<Vec<_>>>()?;
    let tf_mode = num(o.get("tfMode")?)? as u32;
    let separable = match o.get("separable")? {
        Json::Bool(b) => *b,
        _ => return None,
    };
    Some(ProgramBinarySnapshot { shaders, attrib_bindings, frag_data_bindings, tf_varyings, tf_mode, separable })
}

/// Decodes a binary; the error is a user-facing message (TS `decodeProgramBinary`).
pub fn decode_program_binary(bytes: &[u8]) -> Result<ProgramBinarySnapshot, String> {
    let Ok(text) = std::str::from_utf8(bytes) else { return Err("program binary is not valid".to_string()) };
    let Some(body) = text.strip_prefix(MAGIC) else { return Err("program binary has an unknown header".to_string()) };
    let mut p = Parser { b: body.as_bytes(), i: 0 };
    let parsed = p.value(0).and_then(|v| {
        p.ws();
        (p.i == p.b.len()).then_some(v)
    });
    let Some(o) = parsed else { return Err("program binary is corrupt".to_string()) };
    if !matches!(o, Json::Obj(_)) || o.get("v").and_then(num) != Some(VERSION) {
        return Err("program binary has an unsupported version".to_string());
    }
    snapshot_of(&o).ok_or_else(|| "program binary is corrupt".to_string())
}

/// The first `length` bytes of `binary` when `0 <= length < binary.len()` (TS `binaryBytes`).
pub fn binary_bytes(binary: &[u8], length: Option<i64>) -> &[u8] {
    match length {
        Some(n) if n >= 0 && (n as usize) < binary.len() => &binary[..n as usize],
        _ => binary,
    }
}
