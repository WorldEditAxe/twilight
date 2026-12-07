//! State of the `Preprocessor` struct (all fields), constructor, built-in macros and diagnostics.
//! Ports `src/glsl/preprocessor/base.ts`. The TS partial-class chain (base, expand, directives, conditionals)
//! is one struct here with `impl` blocks in `expand.rs`, `directives.rs` and `conditionals.rs`.
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use indexmap::IndexMap;

use crate::fx::FxBuildHasher;

use super::lexer::{lex_source, mk_tok, Kind};
use super::macros::{
    is_dynamic_macro, normalize_body, Cond, Macro, DESKTOP_EXTENSION_MACROS, GLSL_EXTENSION_MACROS,
};
use super::types::PreprocessOptions;

pub struct Preprocessor<'a> {
    pub(crate) errors: Vec<String>,
    pub(crate) warnings: Vec<String>,
    pub(crate) extensions: IndexMap<String, String>,
    pub(crate) pragmas: Vec<String>,
    /// Brace nesting of the emitted code so far (pragmas inside function bodies).
    pub(crate) brace_depth: i64,
    /// Extensions a desktop GLSL source may enable.
    pub(crate) desktop_extensions: HashSet<String>,
    pub(crate) version: i32,
    pub(crate) profile: Option<String>,
    /// Desktop GLSL allows #undef __VERSION__.
    pub(crate) undefined_version: bool,

    pub(crate) macros: HashMap<String, Rc<Macro>, FxBuildHasher>,
    pub(crate) user_defines: HashSet<String>,
    pub(crate) conds: Vec<Cond>,
    pub(crate) line_delta: i64,
    pub(crate) file: i64,
    /// __VERSION__: 110 for a desktop source without #version (GLSL 4.60 §3.3).
    pub(crate) version_macro: i32,
    pub(crate) version_seen: bool,
    pub(crate) seen_content: bool,
    /// A non-preprocessor token was seen (ESSL 3.00: #extension must come before).
    pub(crate) seen_code: bool,
    pub(crate) max_id_length: usize,
    pub(crate) es_extensions: Vec<String>,
    /// Tree locations of the strings being included (GL_ARB_shading_language_include), innermost last.
    pub(crate) include_stack: Vec<String>,
    pub(crate) options: &'a PreprocessOptions<'a>,
    /// Nesting of `expand` calls (macro arguments and bodies expand recursively).
    pub(crate) expand_depth: usize,
}

impl<'a> Preprocessor<'a> {
    pub fn new(options: &'a PreprocessOptions<'a>) -> Self {
        let mut pp = Preprocessor {
            errors: Vec::new(),
            warnings: Vec::new(),
            extensions: IndexMap::new(),
            pragmas: Vec::new(),
            brace_depth: 0,
            desktop_extensions: HashSet::new(),
            version: 110,
            profile: None,
            undefined_version: false,
            macros: HashMap::default(),
            user_defines: HashSet::new(),
            conds: Vec::new(),
            line_delta: 0,
            file: 0,
            version_macro: 110,
            version_seen: false,
            seen_content: false,
            seen_code: false,
            max_id_length: options.max_identifier_length,
            es_extensions: options.es_extensions.clone().unwrap_or_default(),
            include_stack: Vec::new(),
            options,
            expand_depth: 0,
        };
        if options.default_es {
            // ESSL 1.00 unless a #version says otherwise (#version must come first).
            pp.version = 100;
            pp.version_macro = 100;
            pp.profile = Some("es".to_string());
        }
        pp.es_macros();
        let defs = &options.defines;
        pp.user_defines = defs.keys().cloned().collect();
        let ext_defs: Vec<&String> = defs.keys().filter(|n| n.starts_with("GL_")).collect();
        let mut de: HashSet<String> = DESKTOP_EXTENSION_MACROS.iter().map(|s| s.to_string()).collect();
        if ext_defs.is_empty() {
            de.extend(GLSL_EXTENSION_MACROS.iter().map(|s| s.to_string()));
        } else {
            de.extend(ext_defs.into_iter().cloned());
        }
        pp.desktop_extensions = de;
        for (name, value) in defs {
            let lexed = lex_source(&value.replace(['\r', '\n'], " "));
            let toks: Vec<_> = lexed.lines.into_iter().flat_map(|l| l.toks).collect();
            pp.macros.insert(name.clone(), Rc::new(Macro { params: None, body: normalize_body(&toks), builtin: false }));
        }
        pp
    }

    pub(crate) fn is_es(&self) -> bool {
        self.profile.as_deref() == Some("es")
    }

    /// GL_ES and the available extension macros exist exactly for ESSL sources.
    pub(crate) fn es_macros(&mut self) {
        // GL_FRAGMENT_PRECISION_HIGH: highp is supported in every stage (ESSL 1.00 / 3.x section 4.5.4).
        if self.is_es() {
            self.define_builtin("GL_FRAGMENT_PRECISION_HIGH", "1");
        }
        let mut names: Vec<String> = vec!["GL_ES".to_string()];
        names.extend(self.es_extensions.iter().cloned());
        for name in &names {
            if self.is_es() {
                self.define_builtin(name, "1");
            } else if self.macros.get(name).is_some_and(|m| m.builtin) {
                self.macros.remove(name);
            }
        }
        // Desktop-only extensions (no ESSL equivalent).
        for name in DESKTOP_EXTENSION_MACROS {
            if !self.is_es() {
                self.define_builtin(name, "1");
            } else if self.macros.get(name).is_some_and(|m| m.builtin) {
                self.macros.remove(name);
            }
        }
    }

    pub(crate) fn define_builtin(&mut self, name: &str, value: &str) {
        self.macros.insert(
            name.to_string(),
            Rc::new(Macro { params: None, body: vec![mk_tok(Kind::Num, value, 0)], builtin: true }),
        );
    }

    // -- diagnostics ----------------------------------------------------------

    pub(crate) fn rep(&self, phys_line: i64) -> i64 {
        phys_line + self.line_delta
    }
    pub(crate) fn error(&mut self, phys_line: i64, msg: &str) {
        let m = format!("ERROR: {}:{}: {}", self.file, self.rep(phys_line), msg);
        self.errors.push(m);
    }
    pub(crate) fn warn(&mut self, phys_line: i64, msg: &str) {
        let m = format!("WARNING: {}:{}: {}", self.file, self.rep(phys_line), msg);
        self.warnings.push(m);
    }

    pub(crate) fn active(&self) -> bool {
        self.conds.last().is_none_or(|c| c.active)
    }

    pub(crate) fn is_defined(&self, name: &str) -> bool {
        if name == "__VERSION__" && self.undefined_version {
            return false;
        }
        self.macros.contains_key(name) || is_dynamic_macro(name)
    }
}
