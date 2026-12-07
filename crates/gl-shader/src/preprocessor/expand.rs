//! Driver, `#include` and macro expansion (argument collection, substitution, token pasting).
//! Ports `src/glsl/preprocessor/expand.ts`.
use std::collections::HashSet;
use std::rc::Rc;

use super::base::Preprocessor;
use super::lexer::{lex_source, mk_tok, scan_token, HideSet, Kind, Line, Tok};
use super::macros::{emit, is_dynamic_macro, sep_ws, trim_ws, union, LineSource, Macro, Stream};

/// Maximum nesting of macro expansions (see `expand`).
const MAX_EXPAND_DEPTH: usize = 512;

fn plain(t: &Tok, line: i64, hs: Option<HideSet>) -> Tok {
    Tok { kind: t.kind, text: t.text.clone(), line, nl: 0, hs, exp: true }
}

/// Splits `"path"` or `<path>` into (path, angled).
fn include_path(raw: &str) -> Option<(&str, bool)> {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        let inner = &raw[1..raw.len() - 1];
        if !inner.contains('"') {
            return Some((inner, false));
        }
    }
    if raw.len() >= 2 && raw.starts_with('<') && raw.ends_with('>') {
        let inner = &raw[1..raw.len() - 1];
        if !inner.contains(['<', '>']) {
            return Some((inner, true));
        }
    }
    None
}

impl<'a> Preprocessor<'a> {
    // -- driver ---------------------------------------------------------------

    pub fn run(&mut self, source: &str) -> String {
        let lexed = lex_source(source);
        for (line, msg) in &lexed.errors {
            self.errors.push(format!("ERROR: 0:{line}: {msg}"));
        }
        let text = self.run_lines(&lexed.lines);
        let missing: Vec<String> = self
            .conds
            .iter()
            .map(|c| format!("ERROR: {}:{}: '#{}' : unexpected end of file, missing #endif", self.file, c.line, c.directive))
            .collect();
        self.errors.extend(missing);
        text
    }

    /// `#include` (GL_ARB_shading_language_include enabled): the included string, preprocessed in place.
    fn include_directive(&mut self, ln: &Line) -> Option<String> {
        let toks = &ln.toks;
        let mut i = toks.iter().position(|t| t.is_punct("#")).map_or(0, |p| p + 1);
        while i < toks.len() && toks[i].kind == Kind::Ws {
            i += 1;
        }
        if toks.get(i).is_none_or(|t| t.kind != Kind::Id || t.text != "include") || !self.active() {
            return None;
        }
        let beh = self.extensions.get("GL_ARB_shading_language_include").map_or("", |s| s.as_str());
        if !["enable", "require", "warn"].contains(&beh) {
            return None;
        }
        let line = toks[i].line;
        let raw: String = trim_ws(&toks[i + 1..]).iter().map(|t| t.text.as_str()).collect();
        let Some((path, angled)) = include_path(&raw) else {
            self.error(line, "'#include' : expected \"path\" or <path>");
            return Some(String::new());
        };
        let from = self.include_stack.last().cloned();
        let res = match self.options.include {
            Some(f) => f(path, angled, from.as_deref()),
            None => Err("no named strings are available".to_string()),
        };
        let res = match res {
            Err(msg) => {
                self.error(line, &format!("'#include' : {path}: {msg}"));
                return Some(String::new());
            }
            Ok(r) => r,
        };
        if self.include_stack.len() >= 32 {
            self.error(line, "'#include' : includes nested too deeply");
            return Some(String::new());
        }
        let lexed = lex_source(&res.text);
        for (l, msg) in &lexed.errors {
            self.errors.push(format!("ERROR: {}:{}: {}", res.location, l, msg));
        }
        let saved_file = self.file;
        let saved_delta = self.line_delta;
        self.include_stack.push(res.location);
        let out = self.run_lines(&lexed.lines);
        self.include_stack.pop();
        self.file = saved_file;
        self.line_delta = saved_delta;
        Some(out)
    }

    pub(crate) fn run_lines(&mut self, lines: &[Line]) -> String {
        let mut out = String::new();
        let mut i = 0;
        while i < lines.len() {
            let ln = &lines[i];
            if self.max_id_length != 0 && (ln.directive || self.active()) {
                if let Some(long) = ln.toks.iter().find(|t| t.kind == Kind::Id && t.text.len() > self.max_id_length) {
                    let shown: String = long.text.chars().take(32).collect();
                    let (l, m) = (long.line, self.max_id_length);
                    self.error(l, &format!("'{shown}...' : identifier exceeds the maximum length of {m} characters"));
                }
            }
            if ln.directive {
                match self.include_directive(ln) {
                    Some(included) => out.push_str(&included),
                    None => self.directive(ln),
                }
                push_newlines(&mut out, ln.nl_count);
                i += 1;
                continue;
            }
            if !self.active() {
                push_newlines(&mut out, ln.nl_count);
                i += 1;
                continue;
            }
            if ln.toks.iter().any(|t| t.kind != Kind::Ws) {
                self.seen_content = true;
                self.seen_code = true;
            }
            // A line with no macro name (and none of the dynamic ones) expands to itself: its tokens are emitted as they are.
            let plain = self.expand_depth < MAX_EXPAND_DEPTH
                && ln.toks.iter().all(|t| t.kind != Kind::Id || !(self.macros.contains_key(t.text.as_str()) || is_dynamic_macro(&t.text)));
            let (text, last) = if plain {
                self.count_braces(&ln.toks);
                (emit(&ln.toks), i)
            } else {
                let mut stream = Stream::new(&ln.toks, Some(LineSource::new(lines, i)));
                let expanded = self.expand(&mut stream, false);
                self.count_braces(&expanded);
                (emit(&expanded), stream.src.as_ref().map_or(i, |s| s.last))
            };
            let total: usize = lines[i..=last].iter().map(|l| l.nl_count).sum();
            let have = text.bytes().filter(|&b| b == b'\n').count();
            out.push_str(&text);
            push_newlines(&mut out, total.saturating_sub(have));
            i = last + 1;
        }
        out
    }

    /// Brace nesting of the emitted code (pragmas inside function bodies).
    fn count_braces(&mut self, toks: &[Tok]) {
        for t in toks {
            if t.text == "{" {
                self.brace_depth += 1;
            } else if t.text == "}" {
                self.brace_depth = (self.brace_depth - 1).max(0);
            }
        }
    }

    // -- macro expansion ------------------------------------------------------

    pub(crate) fn expand(&mut self, stream: &mut Stream, if_mode: bool) -> Vec<Tok> {
        // Macro arguments / bodies expand recursively on the native stack: bound the nesting (the TS overflows its stack
        // at about 1500 levels and throws a RangeError out of the preprocessor).
        if self.expand_depth >= MAX_EXPAND_DEPTH {
            let line = stream.next().map(|t| t.line).unwrap_or(0);
            self.error(line, "macro expansion nested too deeply");
            return Vec::new();
        }
        self.expand_depth += 1;
        let r = self.expand_inner(stream, if_mode);
        self.expand_depth -= 1;
        r
    }

    fn expand_inner(&mut self, stream: &mut Stream, if_mode: bool) -> Vec<Tok> {
        let mut out: Vec<Tok> = Vec::new();
        while let Some(t) = stream.next() {
            if t.kind != Kind::Id {
                out.push(t);
                continue;
            }
            let name = t.text.clone();
            if if_mode && name == "defined" {
                let d = self.parse_defined(stream, &t);
                out.push(d);
                continue;
            }
            if t.hs.as_ref().is_some_and(|h| h.contains(name.as_str())) {
                out.push(t);
                continue;
            }
            if is_dynamic_macro(&name) && !(name == "__VERSION__" && self.undefined_version) {
                let v: i64 = match name.as_str() {
                    "__LINE__" => self.rep(t.line),
                    "__FILE__" => self.file,
                    _ => self.version_macro as i64,
                };
                out.push(Tok { kind: Kind::Num, text: v.to_string().into(), line: t.line, nl: 0, hs: None, exp: true });
                continue;
            }
            let Some(m) = self.macros.get(name.as_str()).cloned() else {
                out.push(t);
                continue;
            };
            let Some(params) = &m.params else {
                let hs: HideSet = Rc::new(HashSet::from([name.as_str().to_string()]));
                let r = self.subst(&m, None, &union(&t.hs, &hs), &t, if_mode);
                stream.push_front(&r);
                continue;
            };
            // Function-like macro: only an invocation when followed by '('.
            let mut skipped: Vec<Tok> = Vec::new();
            let mut n = stream.next();
            while n.as_ref().is_some_and(|x| x.kind == Kind::Ws) {
                skipped.extend(n.take());
                n = stream.next();
            }
            if n.is_none() {
                let more = stream.src.as_mut().and_then(|s| s.pull_to_paren());
                if let Some(more) = more {
                    stream.push_front(&more);
                    n = stream.next();
                    while n.as_ref().is_some_and(|x| x.kind == Kind::Ws) {
                        n = stream.next();
                    }
                }
            }
            if !n.as_ref().is_some_and(|x| x.is_punct("(")) {
                out.push(t);
                skipped.extend(n);
                stream.push_front(&skipped);
                continue;
            }
            let Some((mut args, rparen)) = self.collect_args(stream, &t) else { continue };
            let np = params.len();
            if np == 0 && args.len() == 1 && trim_ws(&args[0]).is_empty() {
                args.clear();
            }
            if args.len() != np {
                let got = args.len();
                self.error(
                    t.line,
                    &format!("'{name}' : wrong number of arguments in macro invocation (expected {np}, got {got})"),
                );
                continue;
            }
            let mut hs: HashSet<String> = HashSet::new();
            if let (Some(a), Some(b)) = (&t.hs, &rparen.hs) {
                for x in a.iter() {
                    if b.contains(x) {
                        hs.insert(x.clone());
                    }
                }
            }
            hs.insert(name.as_str().to_string());
            let r = self.subst(&m, Some(&args), &Rc::new(hs), &t, if_mode);
            stream.push_front(&r);
        }
        out
    }

    fn collect_args(&mut self, stream: &mut Stream, name_tok: &Tok) -> Option<(Vec<Vec<Tok>>, Tok)> {
        let mut args: Vec<Vec<Tok>> = vec![Vec::new()];
        let mut depth = 1;
        loop {
            let Some(a) = stream.next_pull() else {
                let (l, n) = (name_tok.line, &name_tok.text);
                self.error(l, &format!("'{n}' : end of input in macro invocation (missing ')')"));
                return None;
            };
            if a.kind == Kind::Punct {
                if a.text == "(" {
                    depth += 1;
                } else if a.text == ")" {
                    depth -= 1;
                    if depth == 0 {
                        return Some((args, a));
                    }
                } else if a.text == "," && depth == 1 {
                    args.push(Vec::new());
                    continue;
                }
            }
            let last = args.last_mut()?;
            last.push(if a.kind == Kind::Ws { sep_ws(a.line) } else { a });
        }
    }

    fn subst(&mut self, m: &Macro, args: Option<&Vec<Vec<Tok>>>, hs: &HideSet, inv: &Tok, if_mode: bool) -> Vec<Tok> {
        if m.body.iter().any(|t| t.is_punct("##")) {
            return self.subst_paste(m, args, hs, inv);
        }
        let mut res: Vec<Tok> = Vec::new();
        let mut cache: Vec<Option<Vec<Tok>>> = Vec::new();
        for b in &m.body {
            let k = match (b.kind == Kind::Id, args, &m.params) {
                (true, Some(_), Some(p)) => p.iter().position(|x| *x == b.text),
                _ => None,
            };
            if let (Some(k), Some(args)) = (k, args) {
                if cache.len() <= k {
                    cache.resize(k + 1, None);
                }
                if cache[k].is_none() {
                    let ex = self.expand(&mut Stream::new(trim_ws(&args[k]), None), if_mode);
                    cache[k] = Some(ex);
                }
                for a in cache[k].as_ref().into_iter().flatten() {
                    let h = if a.kind == Kind::Id { Some(union(&a.hs, hs)) } else { None };
                    res.push(plain(a, inv.line, h));
                }
            } else {
                let h = if b.kind == Kind::Id { Some(hs.clone()) } else { None };
                res.push(plain(b, inv.line, h));
            }
        }
        res
    }

    /// Substitution with token pasting (desktop GLSL): operands of '##' use the unexpanded argument tokens; the
    /// pasted spelling is re-lexed as one token.
    fn subst_paste(&mut self, m: &Macro, args: Option<&Vec<Vec<Tok>>>, hs: &HideSet, inv: &Tok) -> Vec<Tok> {
        let arg_of = |t: &Tok| -> Option<Vec<Tok>> {
            let k = match (t.kind == Kind::Id, args, &m.params) {
                (true, Some(_), Some(p)) => p.iter().position(|x| *x == t.text),
                _ => None,
            };
            match (k, args) {
                (Some(k), Some(args)) => Some(trim_ws(&args[k]).iter().filter(|x| x.kind != Kind::Ws).cloned().collect()),
                _ => None,
            }
        };
        let hs_of = |x: &Tok| if x.kind == Kind::Id { Some(hs.clone()) } else { None };
        let mut res: Vec<Tok> = Vec::new();
        let body: Vec<&Tok> = m.body.iter().filter(|t| t.kind != Kind::Ws).collect();
        let mut i = 0;
        while i < body.len() {
            let b = body[i];
            if b.is_punct("##") {
                i += 1;
                let Some(&rhs_tok) = body.get(i) else { break };
                let rhs = arg_of(rhs_tok).unwrap_or_else(|| vec![rhs_tok.clone()]);
                let lhs = res.pop();
                let text: Vec<char> = lhs
                    .as_ref()
                    .map(|l| l.text.as_str())
                    .unwrap_or("")
                    .chars()
                    .chain(rhs.first().map(|r| r.text.as_str()).unwrap_or("").chars())
                    .collect();
                let mut q = 0;
                while q < text.len() {
                    let (kind, end) = scan_token(&text, q);
                    let s: String = text[q..end].iter().collect();
                    let x = mk_tok(kind, &s, inv.line);
                    let h = hs_of(&x);
                    res.push(plain(&x, inv.line, h));
                    q = end;
                }
                for x in rhs.iter().skip(1) {
                    res.push(plain(x, inv.line, hs_of(x)));
                }
                i += 1;
                continue;
            }
            let a = arg_of(b);
            let paste_next = body.get(i + 1).is_some_and(|n| n.is_punct("##"));
            if let Some(a) = a {
                // Arguments not adjacent to '##' are fully macro-expanded first.
                let ex = if paste_next { a } else { self.expand(&mut Stream::new(&a, None), false) };
                for x in &ex {
                    let h = if x.kind == Kind::Id { Some(union(&x.hs, hs)) } else { None };
                    res.push(plain(x, inv.line, h));
                }
            } else {
                res.push(plain(b, inv.line, hs_of(b)));
            }
            if i + 1 < body.len() && !paste_next && !body[i + 1].is_punct("##") {
                res.push(sep_ws(inv.line));
            }
            i += 1;
        }
        res
    }

    fn parse_defined(&mut self, stream: &mut Stream, t: &Tok) -> Tok {
        fn next_non_ws(stream: &mut Stream) -> Option<Tok> {
            let mut n = stream.next();
            while n.as_ref().is_some_and(|x| x.kind == Kind::Ws) {
                n = stream.next();
            }
            n
        }
        let mut n = next_non_ws(stream);
        let mut paren = false;
        if n.as_ref().is_some_and(|x| x.is_punct("(")) {
            paren = true;
            n = next_non_ws(stream);
        }
        let mut value = 0;
        match n {
            Some(x) if x.kind == Kind::Id => {
                value = if self.is_defined(&x.text) { 1 } else { 0 };
                if paren {
                    let c = next_non_ws(stream);
                    if !c.as_ref().is_some_and(|c| c.is_punct(")")) {
                        self.error(t.line, "'defined' : missing ')'");
                        if let Some(c) = c {
                            stream.push_front(&[c]);
                        }
                    }
                }
            }
            other => {
                self.error(t.line, "'defined' : missing macro name");
                if let Some(x) = other {
                    stream.push_front(&[x]);
                }
            }
        }
        Tok { kind: Kind::Num, text: value.to_string().into(), line: t.line, nl: 0, hs: None, exp: true }
    }
}

fn push_newlines(out: &mut String, n: usize) {
    for _ in 0..n {
        out.push('\n');
    }
}
