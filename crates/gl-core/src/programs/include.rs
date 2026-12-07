//! GL_ARB_shading_language_include: named strings in a tree of paths, `#include` in shaders.
//!
//! Ports `src/gl/programs/include.ts` and the `namedStrings` / `pathTokens` / `treeLocation` members of
//! `context-programs.ts`. Names and strings reach these commands as already decoded `&str`s: the API layer
//! applies the `namelen` / `stringlen` arguments (a negative length means NUL terminated) when it reads the C
//! pointers.

use std::collections::HashMap;
use std::rc::Rc;

use gl_shader::translator::stage_types::IncludeResolver;
use gl_shader::preprocessor::IncludeResolved;

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// A named string (`glNamedStringARB`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamedString {
    /// `GL_SHADER_INCLUDE_ARB`.
    pub ty: GLenum,
    pub string: String,
}

/// What `#include` resolves against: the named strings at the time of a compile, and the search paths of
/// glCompileShaderIncludeARB (TS: the closure of `includeResolver`; kept as data so that it is `Send` and can be
/// turned into a resolver whenever the shader is translated again at link time).
#[derive(Clone, Debug, Default)]
pub struct IncludeEnv {
    /// Search paths as tree tokens.
    pub search_paths: Vec<Vec<String>>,
    pub strings: HashMap<String, NamedString>,
}

/// Tokens of a valid pathname (GLSL Appendix A: characters of the GLSL character set but '"' and angled
/// brackets, no white space but spaces, no empty token, no trailing '/'), `None` when invalid; `absolute` requires
/// a leading '/' (TS `GLContextPrograms.pathTokens`).
pub fn path_tokens(p: Option<&str>, absolute: bool) -> Option<Vec<String>> {
    let p = p?;
    if p.is_empty() || (absolute && !p.starts_with('/')) {
        return None;
    }
    let ok = |c: char| c.is_ascii_alphanumeric() || "_.+-/*%[](){}^|&~=!:;,?# ".contains(c);
    if !p.chars().all(ok) || p.ends_with('/') || p.contains("//") {
        return None;
    }
    Some(p.split('/').enumerate().filter(|(i, t)| !(*i == 0 && t.is_empty())).map(|(_, t)| t.to_string()).collect())
}

/// The tree location (normalized absolute path) reached from `base` (tokens) by the path's tokens (TS
/// `GLContextPrograms.treeLocation`).
pub fn tree_location(base: &[String], tokens: &[String]) -> String {
    let mut at: Vec<&str> = base.iter().map(String::as_str).collect();
    for t in tokens {
        match t.as_str() {
            ".." => {
                at.pop();
            }
            "." => {}
            t => at.push(t),
        }
    }
    format!("/{}", at.join("/"))
}

/// `#include` lookup: absolute paths from the root; relative ones from the including string's directory (double
/// quotes in an included string), then each search path in order. The first existing tree location decides: it
/// must have a string (TS `includeResolver`). Builds an `Rc` closure: it must stay inside the share lock like every
/// gl-shader value.
pub fn include_resolver(env: IncludeEnv) -> IncludeResolver {
    Rc::new(move |p: &str, angled: bool, from: Option<&str>| -> Result<IncludeResolved, String> {
        let Some(toks) = path_tokens(Some(p), false) else { return Err("not a valid path".to_string()) };
        let strings = &env.strings;
        let exists = |loc: &str| {
            let prefix = if loc == "/" { "/".to_string() } else { format!("{loc}/") };
            strings.contains_key(loc) || strings.keys().any(|k| k.starts_with(&prefix))
        };
        let found = |loc: &str| match strings.get(loc) {
            Some(e) => Ok(IncludeResolved { text: e.string.clone(), location: loc.to_string() }),
            None => Err("the path has no string associated with it".to_string()),
        };
        if p.starts_with('/') {
            let loc = tree_location(&[], &toks);
            return if exists(&loc) { found(&loc) } else { Err("the path is not in the tree of named strings".to_string()) };
        }
        let mut bases: Vec<Vec<String>> = Vec::new();
        if let (false, Some(from)) = (angled, from) {
            let mut dir: Vec<String> = from.split('/').filter(|s| !s.is_empty()).map(String::from).collect();
            dir.pop();
            bases.push(dir);
        }
        bases.extend(env.search_paths.iter().cloned());
        for b in &bases {
            let loc = tree_location(b, &toks);
            if exists(&loc) {
                return found(&loc);
            }
        }
        Err("the path is not found relative to any search path".to_string())
    })
}

const BAD_NAME: &str = "name is not a valid path beginning with '/'";

impl Context {
    /// Tree location of a named-string name, or `None` when it is no valid absolute path (TS
    /// `namedStringLocation`).
    fn named_string_location(name: Option<&str>) -> Option<String> {
        let toks = path_tokens(name, true)?;
        Some(tree_location(&[], &toks))
    }

    /// `glNamedStringARB`.
    pub fn named_string(&mut self, ty: GLenum, name: Option<&str>, string: Option<&str>) -> GlResult<()> {
        if ty != GL_SHADER_INCLUDE_ARB {
            return Err(GlError::invalid_value("glNamedStringARB: type must be GL_SHADER_INCLUDE_ARB"));
        }
        let Some(string) = string else { return Err(GlError::invalid_value("glNamedStringARB: string is NULL")) };
        let Some(loc) = Self::named_string_location(name) else {
            return Err(GlError::invalid_value(format!("glNamedStringARB: {BAD_NAME}")));
        };
        self.programs.named_strings.insert(loc, NamedString { ty, string: string.to_string() });
        Ok(())
    }

    /// `glDeleteNamedStringARB`.
    pub fn delete_named_string(&mut self, name: Option<&str>) -> GlResult<()> {
        let Some(loc) = Self::named_string_location(name) else {
            return Err(GlError::invalid_value(format!("glDeleteNamedStringARB: {BAD_NAME}")));
        };
        if self.programs.named_strings.remove(&loc).is_none() {
            return Err(GlError::invalid_operation("glDeleteNamedStringARB: no string is associated with the path"));
        }
        Ok(())
    }

    /// `glIsNamedStringARB`.
    pub fn is_named_string(&self, name: Option<&str>) -> bool {
        Self::named_string_location(name).is_some_and(|loc| self.programs.named_strings.contains_key(&loc))
    }

    /// `glGetNamedStringARB`: the string (the C binding writes at most bufSize - 1 characters and a terminator).
    pub fn get_named_string(&mut self, name: Option<&str>) -> GlResult<String> {
        let Some(loc) = Self::named_string_location(name) else {
            return Err(GlError::invalid_value(format!("glGetNamedStringARB: {BAD_NAME}")));
        };
        match self.programs.named_strings.get(&loc) {
            Some(e) => Ok(e.string.clone()),
            None => Err(GlError::invalid_operation("glGetNamedStringARB: no string is associated with the path")),
        }
    }

    /// `glGetNamedStringivARB`.
    pub fn get_named_string_iv(&mut self, name: Option<&str>, pname: GLenum) -> GlResult<i32> {
        let Some(loc) = Self::named_string_location(name) else {
            return Err(GlError::invalid_value(format!("glGetNamedStringivARB: {BAD_NAME}")));
        };
        let Some(e) = self.programs.named_strings.get(&loc) else {
            return Err(GlError::invalid_operation("glGetNamedStringivARB: no string is associated with the path"));
        };
        match pname {
            GL_NAMED_STRING_LENGTH_ARB => Ok(e.string.len() as i32 + 1),
            GL_NAMED_STRING_TYPE_ARB => Ok(e.ty as i32),
            _ => Err(GlError::invalid_enum("glGetNamedStringivARB: invalid pname")),
        }
    }

    /// `glCompileShaderIncludeARB`. `paths`: the search paths (`None` entry: a NULL pointer).
    pub fn compile_shader_include(&mut self, shader: u32, paths: &[Option<String>]) -> GlResult<()> {
        // (INVALID_OPERATION for any name that is not a shader object, unlike glCompileShader.)
        {
            let share = self.share_ref();
            let t = share.lock();
            if !matches!(t.shaders_and_programs.get(shader), Some(super::ShaderOrProgram::Shader(_))) {
                return Err(GlError::invalid_operation("glCompileShaderIncludeARB: not a shader object"));
            }
        }
        if paths.iter().any(Option::is_none) {
            return Err(GlError::invalid_value("glCompileShaderIncludeARB: a search path is NULL"));
        }
        let mut search: Vec<Vec<String>> = Vec::new();
        for p in paths.iter().flatten() {
            let Some(toks) = path_tokens(Some(p), true) else {
                return Err(GlError::invalid_value(format!("glCompileShaderIncludeARB: '{p}' is not a valid path beginning with '/'")));
            };
            search.push(tree_location(&[], &toks).split('/').filter(|s| !s.is_empty()).map(String::from).collect());
        }
        let has_spirv = {
            let share = self.share_ref();
            let t = share.lock();
            t.shader(shader, "glCompileShaderIncludeARB")?.spirv.is_some()
        };
        if has_spirv {
            return Err(GlError::invalid_operation("glCompileShaderIncludeARB: the shader has a SPIR-V binary"));
        }
        self.compile_into(shader, search)
    }
}
