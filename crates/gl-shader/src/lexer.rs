//! Tokenizer for preprocessed GLSL source. Port of `src/glsl/lexer.ts` (`CompileError` lives in `error.rs`).

use crate::jsnum;
pub use crate::error::CompileError;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    Id,
    Int,
    Float,
    Punct,
    Eof,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub kind: TokenKind,
    pub text: String,
    pub line: i64,
    /// For 'int': numeric value (unsigned 32-bit pattern); for 'float': the parsed value.
    pub value: f64,
    /// For 'int': the literal had a u suffix.
    pub unsigned: bool,
    /// For 'int': l / L (int64_t) or ul / UL (uint64_t) suffix (GL_ARB_gpu_shader_int64), with the exact value in `big`.
    pub long: bool,
    pub big: Option<i128>,
    /// For 'float': the literal had an lf / LF suffix (double precision).
    pub double: bool,
    /// For 'float': written as a digit sequence with an f suffix only (`1f`, not a GLSL floating constant).
    pub bare_suffix: bool,
    /// For 'float': hf / HF suffix (float16_t, GL_AMD_gpu_shader_half_float).
    pub half: bool,
}

impl Token {
    fn simple(kind: TokenKind, text: String, line: i64) -> Token {
        Token { kind, text, line, value: 0.0, unsigned: false, long: false, big: None, double: false, bare_suffix: false, half: false }
    }
}

const PUNCTUATORS: &[&str] = &[
    "<<=", ">>=", "...", "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "^^", "+=", "-=", "*=", "/=", "%=",
    "&=", "|=", "^=", "(", ")", "[", "]", "{", "}", ".", ",", ";", ":", "?", "=", "+", "-", "*", "/", "%", "<", ">",
    "!", "~", "&", "|", "^",
];

/// The entries of [`PUNCTUATORS`] that begin with `c`, in the order of that list (so that the first match is the longest).
fn punctuators_from(c: u8) -> &'static [&'static str] {
    match c {
        b'<' => &["<<=", "<<", "<=", "<"],
        b'>' => &[">>=", ">>", ">=", ">"],
        b'.' => &["...", "."],
        b'+' => &["++", "+=", "+"],
        b'-' => &["--", "-=", "-"],
        b'&' => &["&&", "&=", "&"],
        b'|' => &["||", "|=", "|"],
        b'^' => &["^^", "^=", "^"],
        b'=' => &["==", "="],
        b'!' => &["!=", "!"],
        b'*' => &["*=", "*"],
        b'/' => &["/=", "/"],
        b'%' => &["%=", "%"],
        b'(' => &["("],
        b')' => &[")"],
        b'[' => &["["],
        b']' => &["]"],
        b'{' => &["{"],
        b'}' => &["}"],
        b',' => &[","],
        b';' => &[";"],
        b':' => &[":"],
        b'?' => &["?"],
        b'~' => &["~"],
        _ => &[],
    }
}

fn is_ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}
fn is_digit(c: u8) -> bool {
    c.is_ascii_digit()
}
fn is_ident_part(c: u8) -> bool {
    is_ident_start(c) || is_digit(c)
}

/// `src[i]`, or 0 past the end (JS `undefined`, which never matches anything the lexer tests for).
fn at(src: &[u8], i: usize) -> u8 {
    src.get(i).copied().unwrap_or(0)
}

fn slice(src: &str, a: usize, b: usize) -> String {
    String::from_utf8_lossy(&src.as_bytes()[a..b.min(src.len())]).into_owned()
}

pub fn tokenize(src: &str) -> crate::Result<Vec<Token>> {
    let mut tokens: Vec<Token> = Vec::new();
    let b = src.as_bytes();
    let mut i = 0usize;
    let mut line: i64 = 1;
    let n = b.len();
    while i < n {
        let c = b[i];
        if c == b'\n' {
            line += 1;
            i += 1;
            continue;
        }
        if c == b' ' || c == b'\t' || c == b'\r' || c == 0x0c || c == 0x0b {
            i += 1;
            continue;
        }
        // Comments normally are stripped by the preprocessor; handle them anyway.
        if c == b'/' && at(b, i + 1) == b'/' {
            while i < n && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && at(b, i + 1) == b'*' {
            i += 2;
            while i < n && !(b[i] == b'*' && at(b, i + 1) == b'/') {
                if b[i] == b'\n' {
                    line += 1;
                }
                i += 1;
            }
            i += 2;
            continue;
        }
        if is_ident_start(c) {
            let mut j = i + 1;
            while j < n && is_ident_part(b[j]) {
                j += 1;
            }
            tokens.push(Token::simple(TokenKind::Id, slice(src, i, j), line));
            i = j;
            continue;
        }
        if is_digit(c) || (c == b'.' && is_digit(at(b, i + 1))) {
            i = lex_number(src, i, line, &mut tokens)?;
            continue;
        }
        let mut matched = false;
        for p in punctuators_from(c) {
            if b[i..].starts_with(p.as_bytes()) {
                tokens.push(Token::simple(TokenKind::Punct, (*p).to_string(), line));
                i += p.len();
                matched = true;
                break;
            }
        }
        if !matched {
            let ch = src.get(i..).and_then(|s| s.chars().next()).unwrap_or('\u{fffd}');
            return Err(CompileError::new(line, format!("unexpected character '{}'", ch)));
        }
    }
    tokens.push(Token::simple(TokenKind::Eof, "<end of file>".to_string(), line));
    Ok(tokens)
}

/// `BigInt(digits)` in the given radix, saturating (a value beyond `u128` is beyond every limit tested below).
fn parse_big(digits: &str, radix: u32) -> u128 {
    let mut v: u128 = 0;
    for c in digits.bytes() {
        let d = (c as char).to_digit(radix).unwrap_or(0) as u128;
        v = match v.checked_mul(radix as u128).and_then(|x| x.checked_add(d)) {
            Some(x) => x,
            None => return u128::MAX,
        };
    }
    v
}

fn lex_number(src: &str, start: usize, line: i64, out: &mut Vec<Token>) -> crate::Result<usize> {
    let b = src.as_bytes();
    let mut i = start;
    let n = b.len();
    // Hexadecimal integer.
    if b[i] == b'0' && (at(b, i + 1) == b'x' || at(b, i + 1) == b'X') {
        i += 2;
        let digits_start = i;
        while i < n && b[i].is_ascii_hexdigit() {
            i += 1;
        }
        if i == digits_start {
            return Err(CompileError::new(line, "invalid hexadecimal literal"));
        }
        let digits = slice(src, digits_start, i);
        let (len, unsigned, long) = int_suffix(b, i);
        i += len;
        let big = parse_big(&digits, 16);
        push_int(out, slice(src, start, i), line, big, unsigned, long)?;
        return Ok(i);
    }
    while i < n && is_digit(b[i]) {
        i += 1;
    }
    let mut is_float = false;
    if at(b, i) == b'.' {
        is_float = true;
        i += 1;
        while i < n && is_digit(b[i]) {
            i += 1;
        }
    }
    if at(b, i) == b'e' || at(b, i) == b'E' {
        let mut j = i + 1;
        if at(b, j) == b'+' || at(b, j) == b'-' {
            j += 1;
        }
        if is_digit(at(b, j)) {
            is_float = true;
            i = j;
            while i < n && is_digit(b[i]) {
                i += 1;
            }
        }
    }
    let body = slice(src, start, i);
    let mut bare = false;
    let mut is_double = false;
    let mut is_half = false;
    if (at(b, i) == b'h' && at(b, i + 1) == b'f') || (at(b, i) == b'H' && at(b, i + 1) == b'F') {
        is_float = true;
        is_half = true;
        i += 2;
    } else if at(b, i) == b'f' || at(b, i) == b'F' {
        bare = !is_float;
        is_float = true;
        i += 1;
    } else if (at(b, i) == b'l' && at(b, i + 1) == b'f') || (at(b, i) == b'L' && at(b, i + 1) == b'F') {
        is_float = true;
        is_double = true;
        i += 2;
    }
    if is_float {
        let mut t = Token::simple(TokenKind::Float, body.clone(), line);
        t.value = jsnum::parse_float(&body);
        t.double = is_double;
        t.half = is_half;
        t.bare_suffix = bare;
        out.push(t);
        return Ok(i);
    }
    let (len, unsigned, long) = int_suffix(b, i);
    i += len;
    let big = if body.len() > 1 && body.as_bytes()[0] == b'0' {
        if !body.bytes().all(|c| (b'0'..=b'7').contains(&c)) {
            return Err(CompileError::new(line, format!("invalid octal literal {}", body)));
        }
        parse_big(&body[1..], 8)
    } else {
        parse_big(&body, 10)
    };
    push_int(out, slice(src, start, i), line, big, unsigned, long)?;
    if i < n && is_ident_start(b[i]) {
        return Err(CompileError::new(line, format!("invalid suffix on literal {}", slice(src, start, i + 1))));
    }
    Ok(i)
}

/// Integer suffix: u U (uint), l L (int64_t), ul UL (uint64_t). Returns (length, unsigned, long).
fn int_suffix(b: &[u8], i: usize) -> (usize, bool, bool) {
    let a = at(b, i);
    let c = at(b, i + 1);
    if (a == b'u' && c == b'l') || (a == b'U' && c == b'L') {
        return (2, true, true);
    }
    if a == b'u' || a == b'U' {
        return (1, true, false);
    }
    if a == b'l' || a == b'L' {
        return (1, false, true);
    }
    (0, false, false)
}

fn push_int(out: &mut Vec<Token>, text: String, line: i64, big: u128, unsigned: bool, long: bool) -> crate::Result<()> {
    if long {
        if big > 0xffff_ffff_ffff_ffff {
            return Err(CompileError::new(line, format!("integer literal too large: {}", text)));
        }
        let mut t = Token::simple(TokenKind::Int, text, line);
        t.value = (big as u32) as f64;
        t.unsigned = unsigned;
        t.long = true;
        t.big = Some(big as i128);
        out.push(t);
        return Ok(());
    }
    if big > 0xffff_ffff {
        return Err(CompileError::new(line, format!("integer literal too large: {}", text)));
    }
    let mut t = Token::simple(TokenKind::Int, text, line);
    t.value = big as f64;
    t.unsigned = unsigned;
    out.push(t);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn punctuators_from_is_the_list_filtered_by_first_byte() {
        for c in 0..=255u8 {
            let want: Vec<&str> = PUNCTUATORS.iter().copied().filter(|p| p.as_bytes()[0] == c).collect();
            assert_eq!(punctuators_from(c), &want[..], "{}", c as char);
        }
    }
}
