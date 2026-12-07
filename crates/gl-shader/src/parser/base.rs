//! Parser state: `ParseOptions`, the token stream, scopes, identifier checks and qualifier-start checks. Port of
//! `src/glsl/parser/base.ts`. The `Parser` struct is shared by all `impl Parser` blocks of the `parser` modules
//! (TS: a chain of partial classes).

use super::keywords::{AUX, ES100_TYPES, ES_WORDS, INTERP, KEYWORD_VERSION, MEMORY, PRECISION, RESERVED, RESERVED_130, STORAGE};
use crate::ast::Expr;
use crate::error::CompileError;
use crate::fx::FxBuildHasher;
use crate::lexer::{Token, TokenKind};
use crate::types::is_builtin_type_name;
use std::collections::HashSet;

#[derive(Clone, Debug, Default)]
pub struct ParseOptions {
    /// GLSL 4.20+ (ARB_shading_language_420pack): qualifiers may appear in any order.
    pub any_qualifier_order: bool,
    /// Desktop GLSL version: its keywords cannot be used as identifiers.
    pub desktop_version: Option<u32>,
    /// ESSL version (100, 300, 310, 320): its keywords and reserved words cannot be used as identifiers.
    pub es_version: Option<u32>,
    /// Predeclared struct type names (the compatibility built-in uniform types, e.g. gl_LightSourceParameters).
    pub type_names: Option<Vec<String>>,
    /// GL_EXT_gpu_shader4 enabled (GLSL 1.10/1.20): `unsigned int` is uint, `varying out` declares a fragment output,
    /// and centroid / interpolation qualifiers come in either order before `varying`.
    pub gpu_shader4: bool,
    /// EXT_gpu_shader4 / ARB_geometry_shader4: `varying in` / `varying out` are input / output declarations.
    pub varying_in_out: bool,
    /// ESSL 1.00 with GL_EXT_shader_framebuffer_fetch_non_coherent: `layout` is a qualifier keyword (layout(noncoherent)).
    pub es_layout_qualifier: bool,
}

pub struct Parser {
    pub(crate) pos: usize,
    /// Struct type names in scope (types can be declared in nested scopes; we keep a scope stack).
    pub(crate) type_scopes: Vec<HashSet<String, FxBuildHasher>>,
    pub(crate) struct_depth: usize,
    pub(crate) local_prototypes: Vec<crate::ast::FunctionDecl>,
    pub(crate) anon_struct: usize,
    pub(crate) toks: Vec<Token>,
    pub(crate) opts: ParseOptions,
    /// Current nesting of recursive-descent frames (see `MAX_DEPTH`).
    pub(crate) depth: usize,
    /// The `!name` key of a type name that a variable hides, built here by `is_type_name` instead of in a new string.
    hidden_key: std::cell::RefCell<String>,
}

/// `/^[dhf]vec[234]$/`-style helper: `rest` is "2", "3" or "4".
fn is_234(s: &str) -> bool {
    matches!(s, "2" | "3" | "4")
}

/// Nesting limit of expressions / statements (and the length of left-associative operator and postfix chains, which
/// make the tree as deep). Every later pass recurses over the tree on the native stack, ~5-9 KB per level in the
/// worst case: the hostile-input boundary tests verify this limit on an 8 MB release stack (the wasm build links
/// with 16 MB). The TS has no explicit limit: its JS stack overflows at about 1000-2000 levels, which `compileGLSL`
/// reports as `internal compiler error: Maximum call stack size exceeded`, the same log as here.
pub(crate) const MAX_DEPTH: usize = 1024;

impl Parser {
    /// Enter one level of recursion (pair with `self.depth -= 1`).
    pub(crate) fn enter(&mut self) -> crate::Result<()> {
        self.depth += 1;
        self.check_depth(0)
    }
    /// Fail when `depth + extra` levels are too many (`extra`: the length of the operator chain being built).
    pub(crate) fn check_depth(&self, extra: usize) -> crate::Result<()> {
        if self.depth + extra > MAX_DEPTH {
            return Err(crate::CompileError::internal("Maximum call stack size exceeded"));
        }
        Ok(())
    }

    /// Fail when the node just built (on top of already-parsed subtrees) makes the tree too tall for the stack.
    pub(crate) fn bound(&self, e: Expr) -> crate::Result<Expr> {
        self.check_depth(e.height as usize)?;
        Ok(e)
    }

    pub fn new(toks: Vec<Token>, opts: &ParseOptions) -> Parser {
        let mut type_scopes = vec![HashSet::default()];
        for n in opts.type_names.iter().flatten() {
            type_scopes[0].insert(n.clone());
        }
        let mut toks = toks;
        if opts.gpu_shader4 {
            // `unsigned int` (EXT_gpu_shader4's spelling of uint).
            let mut out: Vec<Token> = Vec::with_capacity(toks.len());
            let mut i = 0;
            while i < toks.len() {
                if toks[i].kind == TokenKind::Id
                    && toks[i].text == "unsigned"
                    && toks.get(i + 1).is_some_and(|t| t.kind == TokenKind::Id && t.text == "int")
                {
                    let mut t = toks[i + 1].clone();
                    t.text = "uint".to_string();
                    out.push(t);
                    i += 1;
                } else {
                    out.push(toks[i].clone());
                }
                i += 1;
            }
            toks = out;
        }
        Parser { pos: 0, type_scopes, struct_depth: 0, local_prototypes: Vec::new(), anon_struct: 0, toks, opts: opts.clone(), depth: 0, hidden_key: Default::default() }
    }

    /// JS truthiness of `opts.esVersion`.
    pub(crate) fn es(&self) -> bool {
        self.opts.es_version.is_some_and(|v| v != 0)
    }

    // -- token helpers --------------------------------------------------------
    pub(crate) fn peek_ref(&self, o: usize) -> &Token {
        &self.toks[(self.pos + o).min(self.toks.len() - 1)]
    }
    pub(crate) fn peek(&self, o: usize) -> Token {
        self.peek_ref(o).clone()
    }
    pub(crate) fn next(&mut self) -> Token {
        let t = self.peek(0);
        self.pos += 1;
        t
    }
    /// Moves past the current token (`next` without a copy of it) and gives its line.
    pub(crate) fn skip(&mut self) -> i64 {
        let line = self.peek_ref(0).line;
        self.pos += 1;
        line
    }
    pub(crate) fn is(&self, text: &str, o: usize) -> bool {
        let t = self.peek_ref(o);
        (t.kind == TokenKind::Punct || t.kind == TokenKind::Id) && t.text == text
    }
    pub(crate) fn accept(&mut self, text: &str) -> bool {
        if self.is(text, 0) {
            self.pos += 1;
            return true;
        }
        false
    }
    /// Consumes the token `text`; gives its line.
    pub(crate) fn expect(&mut self, text: &str) -> crate::Result<i64> {
        if !self.is(text, 0) {
            return self.fail(format!("expected '{}' but found '{}'", text, self.peek_ref(0).text));
        }
        Ok(self.skip())
    }
    /// TS `fail(msg)` at the current token's line.
    pub(crate) fn fail<T>(&self, msg: impl Into<String>) -> crate::Result<T> {
        self.fail_at(msg, self.peek_ref(0).line)
    }
    pub(crate) fn fail_at<T>(&self, msg: impl Into<String>, line: i64) -> crate::Result<T> {
        Err(CompileError::new(line, msg))
    }
    pub(crate) fn ident(&mut self) -> crate::Result<String> {
        let t = self.peek(0);
        if t.kind != TokenKind::Id {
            return self.fail(format!("expected identifier but found '{}'", t.text));
        }
        if !self.es() && RESERVED.contains(&t.text) {
            return self.fail(format!("'{}' is a reserved keyword", t.text));
        }
        // Reserved for future use from GLSL 1.30 (before they become keywords): doubles, images, rectangle /
        // buffer samplers, packed, volatile, row_major (1.30 only).
        if let Some(dv) = self.opts.desktop_version {
            if dv >= 130 && (RESERVED_130.contains(&t.text) || (dv == 130 && (t.text == "row_major" || t.text == "packed"))) {
                return self.fail(format!("'{}' is a reserved word", t.text));
            }
        }
        if let Some(ev) = self.opts.es_version.filter(|v| *v != 0) {
            if ES_WORDS.get(ev).is_some_and(|s| s.contains(&t.text)) {
                return self.fail(format!("'{}' is a keyword or reserved word", t.text));
            }
        }
        if let Some(dv) = self.opts.desktop_version.filter(|v| *v != 0) {
            if let Some(kv) = KEYWORD_VERSION.get(&t.text) {
                if dv >= *kv {
                    return self.fail(format!("'{}' is a keyword", t.text));
                }
            }
        }
        self.pos += 1;
        Ok(t.text)
    }

    /// Is `text` declared as a type in an enclosing scope (ignoring hiding entries)?
    fn in_scopes(&self, text: &str) -> bool {
        self.type_scopes.iter().rev().any(|s| s.contains(text))
    }

    pub(crate) fn is_type_name(&self, text: &str) -> crate::Result<bool> {
        let dv = self.opts.desktop_version;
        // GLSL 1.10: the non-square matrix types (1.20 keywords) are ordinary identifiers.
        if dv.is_some_and(|v| v < 120) {
            let b = text.as_bytes();
            if b.len() == 6 && text.starts_with("mat") && is_234(&text[3..4]) && b[4] == b'x' && is_234(&text[5..6]) {
                return Ok(self.in_scopes(text));
            }
        }
        // Before GLSL 1.30 the double types are not even reserved words (ARB_gpu_shader_fp64 needs GLSL 1.50): identifiers.
        if dv.is_some_and(|v| v < 130) && is_double_type(text) {
            return Ok(self.in_scopes(text));
        }
        // ESSL 1.00: the types of later versions (uint, mat2x2, isampler3D, image2D, ...) are ordinary identifiers.
        // (Reserved words of ESSL 1.00 naming desktop types - double, dvec2, ... - are errors, not types.)
        if self.opts.es_version == Some(100) && is_es100_reserved_vec(text) {
            return self.fail(format!("'{}' is a reserved word", text));
        }
        if self.opts.es_version == Some(100)
            && is_builtin_type_name(text)
            && !ES100_TYPES.contains(text)
            && !ES_WORDS.v100.contains(text)
        {
            return Ok(self.in_scopes(text));
        }
        if is_builtin_type_name(text) {
            return Ok(true);
        }
        let mut hidden = self.hidden_key.borrow_mut();
        hidden.clear();
        hidden.push('!');
        hidden.push_str(text);
        for s in self.type_scopes.iter().rev() {
            if s.contains(&*hidden) {
                return Ok(false);
            }
            if s.contains(text) {
                return Ok(true);
            }
        }
        Ok(false)
    }
    pub(crate) fn push_scope(&mut self) {
        self.type_scopes.push(HashSet::default());
    }
    pub(crate) fn pop_scope(&mut self) {
        self.type_scopes.pop();
    }

    pub(crate) fn is_qualifier_start(&self, t: &Token) -> bool {
        if t.kind != TokenKind::Id {
            return false;
        }
        let s = t.text.as_str();
        // ESSL 1.00 has only its own qualifiers (coherent, smooth, layout, ... are identifiers there).
        if self.opts.es_version == Some(100) && !ES_WORDS.v100.contains(s) && !(s == "layout" && self.opts.es_layout_qualifier) {
            return false;
        }
        // A word that is not yet a keyword in this GLSL version (`sample`, `patch`, ...) followed by what can only follow a
        // variable name is an identifier (`out float sample[32];` in GLSL 1.30).
        let kv = KEYWORD_VERSION.get(s);
        let next = self.peek_ref(1);
        if let (Some(dv), Some(kv)) = (self.opts.desktop_version, kv) {
            if *kv > dv
                && s != "layout"
                && s != "subroutine"
                && next.kind == TokenKind::Punct
                && ["[", ",", "=", ")", "."].contains(&next.text.as_str())
            {
                return false;
            }
        }
        STORAGE.contains(s)
            || AUX.contains(s)
            || INTERP.contains(s)
            || MEMORY.contains(s)
            || PRECISION.contains(s)
            || s == "layout"
            || s == "invariant"
            || s == "precise"
            || s == "subroutine"
    }
}

/// `/^(double|dvec[234]|dmat[234](x[234])?)$/`
fn is_double_type(t: &str) -> bool {
    if t == "double" {
        return true;
    }
    if let Some(r) = t.strip_prefix("dvec") {
        return is_234(r);
    }
    if let Some(r) = t.strip_prefix("dmat") {
        let b = r.as_bytes();
        return (r.len() == 1 && is_234(r)) || (r.len() == 3 && is_234(&r[0..1]) && b[1] == b'x' && is_234(&r[2..3]));
    }
    false
}

/// `/^(double|[dhf]vec[234])$/`
fn is_es100_reserved_vec(t: &str) -> bool {
    if t == "double" {
        return true;
    }
    ["dvec", "hvec", "fvec"].iter().any(|p| t.strip_prefix(p).is_some_and(is_234))
}
