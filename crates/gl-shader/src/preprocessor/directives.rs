//! Directive dispatch, `#define` / `#undef` / `#extension` / `#version` / `#line`.
//! Ports `src/glsl/preprocessor/directives.ts`.
use std::sync::LazyLock;

use regex::Regex;

use super::base::Preprocessor;
use super::lexer::{Kind, Line, Tok};
use super::macros::{
    is_dynamic_macro, normalize_body, parse_int_literal, same_macro, tok_text, trim_ws, Cond, Macro, Stream,
};

static PRAGMA_DEBUG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(debug|optimize)\s*\(").unwrap());
static LINE_PATH: LazyLock<Regex> = LazyLock::new(|| Regex::new(r#"^\S+\s*"[^"]*"$"#).unwrap());

impl<'a> Preprocessor<'a> {
    // -- directives -----------------------------------------------------------

    pub(crate) fn directive(&mut self, ln: &Line) {
        let toks = &ln.toks;
        let Some(hash) = toks.iter().position(|t| t.is_punct("#")) else { return };
        let hash_line = toks[hash].line;
        let mut i = hash + 1;
        while i < toks.len() && toks[i].kind == Kind::Ws {
            i += 1;
        }
        if i >= toks.len() {
            return; // null directive
        }
        let name_tok = &toks[i];
        let rest = &toks[i + 1..];
        let name = if name_tok.kind == Kind::Id { name_tok.text.as_str() } else { "" };
        let next_line_phys = (ln.start_n + ln.nl_count + 1) as i64;

        match name {
            "if" | "ifdef" | "ifndef" => {
                let parent_active = self.active();
                let mut v = false;
                if parent_active {
                    if name == "if" {
                        v = self.eval_if(rest, hash_line, "#if");
                    } else {
                        let id = self.single_name(rest, hash_line, &format!("#{name}"));
                        v = id.is_some_and(|id| self.is_defined(&id) == (name == "ifdef"));
                    }
                }
                let line = self.rep(hash_line);
                self.conds.push(Cond {
                    parent_active,
                    taken: v,
                    active: v,
                    saw_else: false,
                    line,
                    directive: name.to_string(),
                });
            }
            "elif" => {
                let Some(top) = self.conds.last() else {
                    if self.active() {
                        self.error(hash_line, "'#elif' : #elif without #if");
                    }
                    self.seen_content = true;
                    return;
                };
                let (saw_else, parent_active, taken) = (top.saw_else, top.parent_active, top.taken);
                if saw_else {
                    if parent_active {
                        self.error(hash_line, "'#elif' : #elif after #else");
                    }
                    if let Some(t) = self.conds.last_mut() {
                        t.active = false;
                    }
                } else if !parent_active || taken {
                    if let Some(t) = self.conds.last_mut() {
                        t.active = false;
                    }
                } else {
                    let v = self.eval_if(rest, hash_line, "#elif");
                    if let Some(t) = self.conds.last_mut() {
                        t.active = v;
                        t.taken = v;
                    }
                }
            }
            "else" => {
                let Some(top) = self.conds.last() else {
                    self.error(hash_line, "'#else' : #else without #if");
                    self.seen_content = true;
                    return;
                };
                let (saw_else, parent_active) = (top.saw_else, top.parent_active);
                if saw_else && parent_active {
                    self.error(hash_line, "'#else' : #else after #else");
                }
                if parent_active {
                    self.extra_tokens(rest, hash_line, "#else");
                }
                if let Some(t) = self.conds.last_mut() {
                    t.saw_else = true;
                    t.active = t.parent_active && !t.taken;
                    t.taken = true;
                }
            }
            "endif" => {
                let Some(top) = self.conds.pop() else {
                    self.error(hash_line, "'#endif' : #endif without #if");
                    self.seen_content = true;
                    return;
                };
                if top.parent_active {
                    self.extra_tokens(rest, hash_line, "#endif");
                }
            }
            _ => {
                if !self.active() {
                    return;
                }
                match name {
                    "define" => self.do_define(rest, hash_line),
                    "undef" => self.do_undef(rest, hash_line),
                    "error" => self.error(hash_line, &format!("'#error' : {}", tok_text(rest))),
                    "pragma" => {
                        // GLSL 1.10 section 3.3: #pragma debug / optimize only outside function definitions.
                        let text = tok_text(rest);
                        if !self.is_es() && self.brace_depth > 0 && PRAGMA_DEBUG.is_match(&text) {
                            self.error(
                                hash_line,
                                &format!("'#pragma' : '{text}' can only be used outside function definitions"),
                            );
                        }
                        self.pragmas.push(text);
                    }
                    "extension" => self.do_extension(rest, hash_line),
                    "version" => self.do_version(rest, hash_line),
                    "line" => self.do_line(rest, hash_line, next_line_phys),
                    _ => self.error(hash_line, &format!("'#{}' : invalid directive", name_tok.text)),
                }
            }
        }
        self.seen_content = true;
    }

    fn extra_tokens(&mut self, rest: &[Tok], line: i64, dir: &str) {
        if rest.iter().any(|t| t.kind != Kind::Ws) {
            let msg = format!("'{dir}' : unexpected tokens following directive");
            if self.desktop() || self.options.es_only {
                self.error(line, &msg);
            } else {
                self.warn(line, &msg);
            }
        }
    }

    fn single_name(&mut self, rest: &[Tok], line: i64, dir: &str) -> Option<String> {
        let toks = trim_ws(rest);
        if toks.is_empty() || toks[0].kind != Kind::Id {
            self.error(line, &format!("'{dir}' : expected macro name"));
            return None;
        }
        if toks.len() > 1 {
            let msg = format!("'{dir}' : unexpected tokens following directive");
            if self.desktop() || self.options.es_only {
                self.error(line, &msg);
                return None;
            }
            self.warn(line, &msg);
        }
        Some(toks[0].text.as_str().to_string())
    }

    fn check_macro_name(&mut self, name: &str, line: i64, dir: &str) -> bool {
        if self.user_defines.contains(name) {
            return true;
        }
        if name == "defined" {
            self.error(line, &format!("'{dir}' : \"defined\" can't be used as a macro name"));
            return false;
        }
        if name.starts_with("GL_") {
            self.error(line, &format!("'{dir}' : names beginning with \"GL_\" can't be (un)defined: {name}"));
            return false;
        }
        if name.contains("__") && !self.desktop() {
            // ESSL 3.00 section 3.4: reserved, but (un)defining one is not an error (an error in ESSL 1.00).
            if self.is_es() && self.version >= 300 {
                self.warn(line, &format!("'{dir}' : names containing consecutive underscores are reserved: {name}"));
                return true;
            }
            self.error(line, &format!("'{dir}' : names containing consecutive underscores are reserved: {name}"));
            return false;
        }
        true
    }

    fn do_define(&mut self, rest: &[Tok], line: i64) {
        let mut i = 0;
        while i < rest.len() && rest[i].kind == Kind::Ws {
            i += 1;
        }
        let Some(name_tok) = rest.get(i).filter(|t| t.kind == Kind::Id) else {
            self.error(line, "'#define' : expected macro name");
            return;
        };
        let name = name_tok.text.as_str().to_string();
        if !self.check_macro_name(&name, line, "#define") {
            return;
        }
        i += 1;
        let mut params: Option<Vec<String>> = None;
        if i < rest.len() && rest[i].is_punct("(") {
            let mut ps: Vec<String> = Vec::new();
            i += 1;
            while i < rest.len() && rest[i].kind == Kind::Ws {
                i += 1;
            }
            if i < rest.len() && rest[i].is_punct(")") {
                i += 1;
            } else {
                loop {
                    while i < rest.len() && rest[i].kind == Kind::Ws {
                        i += 1;
                    }
                    let Some(p) = rest.get(i).filter(|p| p.kind == Kind::Id) else {
                        self.error(line, &format!("'#define' : invalid parameter list for macro {name}"));
                        return;
                    };
                    if ps.iter().any(|x| *x == p.text) {
                        self.error(line, &format!("'#define' : duplicate macro parameter name: {}", p.text));
                        return;
                    }
                    ps.push(p.text.as_str().to_string());
                    i += 1;
                    while i < rest.len() && rest[i].kind == Kind::Ws {
                        i += 1;
                    }
                    match rest.get(i) {
                        Some(sep) if sep.is_punct(",") => {
                            i += 1;
                            continue;
                        }
                        Some(sep) if sep.is_punct(")") => {
                            i += 1;
                            break;
                        }
                        _ => {
                            self.error(line, &format!("'#define' : invalid parameter list for macro {name}"));
                            return;
                        }
                    }
                }
            }
            params = Some(ps);
        }
        let body = normalize_body(&rest[i..]);
        let desktop = self.desktop();
        if body.iter().any(|t| t.kind == Kind::Punct && (t.text == "#" || (t.text == "##" && !desktop))) {
            self.error(line, &format!("'#define' : '#' and '##' operators are not supported in macro {name}"));
            return;
        }
        let last = body.len().wrapping_sub(1);
        if body.iter().enumerate().any(|(k, t)| t.is_punct("##") && (k == 0 || k == last)) {
            self.error(line, &format!("'#define' : '##' cannot appear at either end of a macro body: {name}"));
            return;
        }
        if let Some(existing) = self.macros.get(&name) {
            if existing.builtin {
                self.error(line, &format!("'#define' : can't redefine predefined macro {name}"));
                return;
            }
            if !same_macro(existing, &params, &body) {
                self.error(line, &format!("'#define' : macro redefined with a different definition: {name}"));
            }
            return;
        }
        self.macros.insert(name, std::rc::Rc::new(Macro { params, body, builtin: false }));
    }

    fn do_undef(&mut self, rest: &[Tok], line: i64) {
        let Some(name) = self.single_name(rest, line, "#undef") else { return };
        if self.desktop() && name == "__VERSION__" {
            self.undefined_version = true;
            return;
        }
        if is_dynamic_macro(&name) || self.macros.get(&name).is_some_and(|m| m.builtin) {
            self.error(line, &format!("'#undef' : can't undefine predefined macro {name}"));
            return;
        }
        if !self.check_macro_name(&name, line, "#undef") {
            return;
        }
        self.macros.remove(&name);
    }

    fn do_extension(&mut self, rest: &[Tok], line: i64) {
        let toks: Vec<&Tok> = rest.iter().filter(|t| t.kind != Kind::Ws).collect();
        // ESSL 3.00 section 3.5: #extension directives occur before any non-preprocessor tokens.
        if self.is_es() && self.version >= 300 && self.seen_code {
            self.error(line, "'#extension' : extension directives must occur before any non-preprocessor tokens");
            return;
        }
        if toks.len() != 3 || toks[0].kind != Kind::Id || toks[1].text != ":" || toks[2].kind != Kind::Id {
            self.error(line, "'#extension' : syntax error, expected '#extension name : behavior'");
            return;
        }
        let ext = toks[0].text.as_str();
        let behavior = toks[2].text.as_str();
        if !["enable", "require", "warn", "disable"].contains(&behavior) {
            self.error(line, &format!("'#extension' : invalid behavior '{behavior}'"));
            return;
        }
        if ext == "all" && (behavior == "enable" || behavior == "require") {
            self.error(line, &format!("'#extension' : extension 'all' cannot have '{behavior}' behavior"));
            return;
        }
        if self.is_es() && ext != "all" && !self.es_extensions.iter().any(|e| e == ext) {
            if behavior == "require" {
                self.error(line, &format!("'#extension' : extension '{ext}' is not supported"));
                return;
            }
            if behavior != "disable" {
                self.warn(line, &format!("'#extension' : extension '{ext}' is not supported"));
            }
        }
        if !self.is_es() && ext != "all" && !self.desktop_extensions.contains(ext) {
            // GLSL 4.60 section 3.3: require of an unsupported extension is an error, enable/warn a warning.
            if behavior == "require" {
                self.error(line, &format!("'#extension' : extension '{ext}' is not supported"));
                return;
            }
            if behavior != "disable" {
                self.warn(line, &format!("'#extension' : extension '{ext}' is not supported"));
            } else {
                self.extensions.insert(ext.to_string(), behavior.to_string());
            }
            return;
        }
        // '#extension all : disable' disables every extension named before it (the shader's final extension state
        // decides, as in ANGLE: WebGL 1 glsl/misc/extension-enable-and-disable disables an extension at the end).
        if ext == "all" && behavior == "disable" {
            for v in self.extensions.values_mut() {
                *v = behavior.to_string();
            }
        }
        self.extensions.insert(ext.to_string(), behavior.to_string());
    }

    /// Desktop GLSL (an explicit #version that is not an ES version): desktop preprocessor rules apply.
    pub(crate) fn desktop(&self) -> bool {
        self.version_seen && !self.is_es() && self.version != 100
    }

    fn do_version(&mut self, rest: &[Tok], line: i64) {
        if self.version_seen {
            self.error(line, "'#version' : #version already specified");
            return;
        }
        if self.seen_content {
            self.error(line, "'#version' : must occur first in shader (before any other statement)");
        }
        self.version_seen = true;
        let toks: Vec<&Tok> = rest.iter().filter(|t| t.kind != Kind::Ws).collect();
        let v = toks.first().filter(|t| t.kind == Kind::Num).and_then(|t| parse_int_literal(&t.text));
        let Some(v) = v else {
            self.error(line, "'#version' : expected version number");
            return;
        };
        self.version = v;
        self.version_macro = v;
        // `#version 100` is ESSL 1.00 (desktop GLSL starts at 110); a desktop version overrides defaultES.
        self.profile = if v == 100 { Some("es".to_string()) } else { None };
        let es_profile = toks.get(1).is_some_and(|t| t.text == "es");
        let valid: &[i32] = if es_profile {
            &[300, 310, 320]
        } else {
            &[100, 110, 120, 130, 140, 150, 330, 400, 410, 420, 430, 440, 450, 460]
        };
        if !valid.contains(&v) {
            self.error(line, &format!("'#version' : version number {v} not supported"));
        } else if self.options.es_only && v != 100 && !es_profile {
            self.error(
                line,
                &format!("'#version' : version number {v} not supported (an OpenGL ES context accepts ESSL versions only)"),
            );
        }
        if toks.len() >= 2 {
            let p = toks[1].text.as_str();
            if toks[1].kind != Kind::Id || !["core", "compatibility", "es"].contains(&p) {
                self.error(line, &format!("'#version' : invalid profile name '{p}'"));
            } else {
                self.profile = Some(p.to_string());
                if p == "compatibility" {
                    self.define_builtin("GL_compatibility_profile", "1");
                }
                if p == "core" {
                    self.define_builtin("GL_core_profile", "1");
                }
                // ESSL 3.00 section 3.3: '#version 300 es' must be on the first line (no preceding comments or
                // newlines). Only the WebGL layer (ESSL sources by default, not a native ES context) enforces it, as
                // ANGLE does; native ES and desktop drivers accept comments first (Piglit's generated tests start with
                // a comment block).
                if p == "es" && v >= 300 && line != 1 && self.options.default_es && !self.options.es_only {
                    self.error(line, "'#version' : #version 300 es must be on the first line of the shader");
                }
            }
            if toks.len() > 2 {
                self.error(line, "'#version' : unexpected tokens following profile");
            }
        }
        // GL_core_profile: GLSL 1.50+ with the (default) core profile.
        if v >= 150 && !es_profile && v != 100 && toks.len() < 2 {
            self.define_builtin("GL_core_profile", "1");
        }
        // GLSL 1.30 section 4.5.4: desktop GLSL defines GL_FRAGMENT_PRECISION_HIGH as 1 in every stage.
        if v >= 130 && !es_profile {
            self.define_builtin("GL_FRAGMENT_PRECISION_HIGH", "1");
        }
        self.es_macros();
    }

    fn do_line(&mut self, rest: &[Tok], line: i64, next_line_phys: i64) {
        let expanded = self.expand(&mut Stream::new(trim_ws(rest), None), false);
        let toks: Vec<&Tok> = expanded.iter().filter(|t| t.kind != Kind::Ws).collect();
        let n = toks.first().filter(|t| t.kind == Kind::Num).and_then(|t| parse_int_literal(&t.text));
        let Some(n) = n else {
            self.error(line, "'#line' : expected line number");
            return;
        };
        let mut file: Option<i32> = None;
        // GL_ARB_shading_language_include: #line <line> "<path>".
        let include_on = ["enable", "require", "warn"]
            .contains(&self.extensions.get("GL_ARB_shading_language_include").map_or("", |s| s.as_str()));
        if toks.len() >= 2 && toks[1].text == "\"" && include_on {
            let raw: String = trim_ws(rest).iter().map(|t| t.text.as_str()).collect();
            if !LINE_PATH.is_match(&raw) {
                self.error(line, "'#line' : expected a quoted path");
            }
            self.line_delta = n as i64 - next_line_phys;
            return;
        }
        if toks.len() >= 2 {
            file = if toks[1].kind == Kind::Num { parse_int_literal(&toks[1].text) } else { None };
            if file.is_none() {
                self.error(line, "'#line' : expected source string number");
                return;
            }
            if toks.len() > 2 {
                self.error(line, "'#line' : unexpected tokens following directive");
            }
        }
        self.line_delta = n as i64 - next_line_phys;
        if let Some(f) = file {
            self.file = f as i64;
        }
    }
}
