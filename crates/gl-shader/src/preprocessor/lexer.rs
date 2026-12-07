//! Preprocessor lexer and token types (identifiers, numbers, punctuators, whitespace, logical lines).
//! Ports `src/glsl/preprocessor/lexer.ts`.
use std::collections::HashSet;
use std::fmt;
use std::ops::Deref;
use std::rc::Rc;

use crate::fx::FxBuildHasher;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Id,
    Num,
    Punct,
    Ws,
    Other,
}

pub type HideSet = Rc<HashSet<String>>;

/// The text of a token. It is shared, so copying a token (the expansion copies a great many) does not copy its text,
/// and the lexer gives equal texts one allocation.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Text(Rc<str>);

impl Text {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl Deref for Text {
    type Target = str;
    fn deref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Text {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for Text {
    fn from(s: &str) -> Text {
        Text(Rc::from(s))
    }
}

impl From<String> for Text {
    fn from(s: String) -> Text {
        Text(Rc::from(s))
    }
}

impl PartialEq<&str> for Text {
    fn eq(&self, other: &&str) -> bool {
        &*self.0 == *other
    }
}

impl PartialEq<Text> for String {
    fn eq(&self, other: &Text) -> bool {
        self.as_str() == &*other.0
    }
}

/// The texts one source has given so far (see [`Text`]).
#[derive(Default)]
struct Interner(HashSet<Rc<str>, FxBuildHasher>);

impl Interner {
    fn text(&mut self, s: &str) -> Text {
        if let Some(t) = self.0.get(s) {
            return Text(t.clone());
        }
        let t: Rc<str> = Rc::from(s);
        self.0.insert(t.clone());
        Text(t)
    }
}

#[derive(Clone, Debug)]
pub struct Tok {
    pub kind: Kind,
    pub text: Text,
    /// Physical (1-based) source line of the token.
    pub line: i64,
    /// Number of newlines hidden inside this token (block comments only).
    pub nl: usize,
    /// Hide set: names of macros that must not be expanded for this token.
    pub hs: Option<HideSet>,
    /// True when the token was produced by macro expansion.
    #[allow(dead_code)] // kept for parity with the TS token record (never read there either)
    pub exp: bool,
}

impl Tok {
    pub fn is_punct(&self, s: &str) -> bool {
        self.kind == Kind::Punct && self.text == s
    }
}

pub struct Line {
    pub toks: Vec<Tok>,
    /// Number of newline characters of the original source before this line.
    pub start_n: usize,
    /// Number of original newline characters this logical line accounts for.
    pub nl_count: usize,
    pub directive: bool,
}

const PUNCT2: [&str; 19] = [
    "++", "--", "<<", ">>", "<=", ">=", "==", "!=", "&&", "||", "^^", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=",
];
const PUNCT1: &str = "+-*/%<>=!~&|^?:;,.()[]{}#";

fn is_id_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}
fn is_digit(c: char) -> bool {
    c.is_ascii_digit()
}
fn is_id_char(c: char) -> bool {
    is_id_start(c) || is_digit(c)
}
fn is_ws_char(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\x0b' | '\x0c' | '\r')
}

/// Scans one non-whitespace, non-comment token at `pos` (s[pos] must not be '\n'); returns (kind, end).
pub fn scan_token(s: &[char], pos: usize) -> (Kind, usize) {
    let c = s[pos];
    if is_id_start(c) {
        let mut e = pos + 1;
        while e < s.len() && is_id_char(s[e]) {
            e += 1;
        }
        return (Kind::Id, e);
    }
    if is_digit(c) || (c == '.' && pos + 1 < s.len() && is_digit(s[pos + 1])) {
        // pp-number
        let mut e = pos + 1;
        while e < s.len() {
            let d = s[e];
            if (d == '+' || d == '-') && (s[e - 1] == 'e' || s[e - 1] == 'E') {
                e += 1;
            } else if is_id_char(d) || d == '.' {
                e += 1;
            } else {
                break;
            }
        }
        return (Kind::Num, e);
    }
    if pos + 3 <= s.len() && (c == '<' || c == '>') && s[pos + 1] == c && s[pos + 2] == '=' {
        return (Kind::Punct, pos + 3);
    }
    if pos + 2 <= s.len() {
        let d = s[pos + 1];
        if (c == '#' && d == '#') || PUNCT2.iter().any(|p| c == p.as_bytes()[0] as char && d == p.as_bytes()[1] as char) {
            return (Kind::Punct, pos + 2);
        }
    }
    if PUNCT1.contains(c) {
        return (Kind::Punct, pos + 1);
    }
    (Kind::Other, pos + 1)
}

/// Whether emitting `a` directly followed by `b` would lex differently.
pub fn would_merge(a: &str, b: &str) -> bool {
    if a.ends_with('/') && (b.starts_with('/') || b.starts_with('*')) {
        return true;
    }
    // (Tokens are short: the concatenation lives on the stack unless it does not fit.)
    let mut stack = ['\0'; 48];
    let mut n = 0;
    let mut heap: Vec<char> = Vec::new();
    for ch in a.chars().chain(b.chars()) {
        if heap.is_empty() && n < stack.len() {
            stack[n] = ch;
            n += 1;
        } else {
            if heap.is_empty() {
                heap.extend_from_slice(&stack[..n]);
            }
            heap.push(ch);
        }
    }
    let s: &[char] = if heap.is_empty() { &stack[..n] } else { &heap };
    if s.is_empty() {
        // TS: scanToken on an empty string reads s[0] === undefined; cannot happen (tokens are non-empty).
        return false;
    }
    scan_token(s, 0).1 != a.chars().count()
}

pub fn mk_tok(kind: Kind, text: &str, line: i64) -> Tok {
    thread_local! {
        /// The separator of the expansion and of the comments, made at every macro argument and every comment.
        static SPACE: Text = Text::from(" ");
    }
    let text = if text == " " { SPACE.with(Text::clone) } else { Text::from(text) };
    Tok { kind, text, line, nl: 0, hs: None, exp: false }
}

pub struct LexOutput {
    pub lines: Vec<Line>,
    #[allow(dead_code)]
    pub total_nl: usize,
    /// Lexical errors `(physical line, message)` in order.
    pub errors: Vec<(i64, String)>,
}

/// Splices continuation lines and lexes the source into logical lines.
pub fn lex_source(source: &str) -> LexOutput {
    let mut errors: Vec<(i64, String)> = Vec::new();
    // \r\n? -> \n
    let mut src: Vec<char> = Vec::with_capacity(source.len());
    {
        let mut it = source.chars().peekable();
        while let Some(c) = it.next() {
            if c == '\r' {
                if it.peek() == Some(&'\n') {
                    it.next();
                }
                src.push('\n');
            } else {
                src.push(c);
            }
        }
    }
    // Phase 1: line splicing, recording the physical line of each character.
    let mut s: Vec<char> = Vec::with_capacity(src.len());
    let mut phys: Vec<i64> = Vec::with_capacity(src.len() + 1);
    let mut line: i64 = 1;
    let mut i = 0;
    while i < src.len() {
        let c = src[i];
        if c == '\\' && src.get(i + 1) == Some(&'\n') {
            line += 1;
            i += 2;
            continue;
        }
        s.push(c);
        phys.push(line);
        if c == '\n' {
            line += 1;
        }
        i += 1;
    }
    phys.push(line);
    let total_nl = (line - 1) as usize;

    // Phase 2: tokenization into logical lines.
    let mut lines: Vec<Line> = Vec::new();
    let mut toks: Vec<Tok> = Vec::new();
    let mut texts = Interner::default();
    let mut scratch = String::new();
    let mut start_n: usize = 0;
    let mut pos = 0;
    fn finish(lines: &mut Vec<Line>, toks: Vec<Tok>, start_n: usize, nl_count: usize) {
        let directive = toks.iter().find(|t| t.kind != Kind::Ws).is_some_and(|f| f.is_punct("#"));
        lines.push(Line { toks, start_n, nl_count, directive });
    }
    loop {
        if pos >= s.len() {
            finish(&mut lines, toks.drain(..).collect(), start_n, total_nl - start_n);
            break;
        }
        let c = s[pos];
        if c == '\n' {
            finish(&mut lines, toks.drain(..).collect(), start_n, phys[pos] as usize - start_n);
            start_n = phys[pos] as usize;
            pos += 1;
            continue;
        }
        if is_ws_char(c) {
            let mut e = pos + 1;
            while e < s.len() && is_ws_char(s[e]) {
                e += 1;
            }
            scratch.clear();
            scratch.extend(s[pos..e].iter().map(|&ch| if ch == '\r' { ' ' } else { ch }));
            toks.push(Tok { kind: Kind::Ws, text: texts.text(&scratch), line: phys[pos], nl: 0, hs: None, exp: false });
            pos = e;
            continue;
        }
        if c == '/' && s.get(pos + 1) == Some(&'/') {
            let mut e = pos + 2;
            while e < s.len() && s[e] != '\n' {
                e += 1;
            }
            toks.push(Tok { kind: Kind::Ws, text: texts.text(" "), line: phys[pos], nl: 0, hs: None, exp: false });
            pos = e;
            continue;
        }
        if c == '/' && s.get(pos + 1) == Some(&'*') {
            let mut close = None;
            let mut k = pos + 2;
            while k + 1 < s.len() {
                if s[k] == '*' && s[k + 1] == '/' {
                    close = Some(k);
                    break;
                }
                k += 1;
            }
            let e = match close {
                Some(k) => k + 2,
                None => s.len(),
            };
            if close.is_none() {
                errors.push((phys[pos], "'/*' : unterminated block comment".to_string()));
            }
            let nl = s[pos..e].iter().filter(|&&ch| ch == '\n').count();
            toks.push(Tok { kind: Kind::Ws, text: texts.text(" "), line: phys[pos], nl, hs: None, exp: false });
            pos = e;
            continue;
        }
        let (kind, end) = scan_token(&s, pos);
        scratch.clear();
        scratch.extend(s[pos..end].iter());
        toks.push(Tok { kind, text: texts.text(&scratch), line: phys[pos], nl: 0, hs: None, exp: false });
        pos = end;
    }
    LexOutput { lines, total_nl, errors }
}
