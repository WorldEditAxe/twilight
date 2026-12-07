//! Public entry: preprocess, parse and translate GLSL sources. Ports `src/glsl/translator/compile.ts`.
use std::rc::Rc;
use std::sync::LazyLock;

use indexmap::{IndexMap, IndexSet};
use regex::Regex;

use crate::ast::TranslationUnit;
use crate::compat::COMPAT_STRUCT_NAMES;
use crate::error::CompileError;
use crate::parser::{parse, ParseOptions};
use crate::preprocessor::{preprocess, PreprocessOptions, PreprocessResult};
use crate::types::set_implicit_conversions;

use super::base::Translator;
use super::stage_types::{ShaderStage, TranslateOptions, TranslatedStage};
use super::symbols::ESSL320_CORE_EXTENSIONS;

/// `compileGLSL` result: `stage` is set when `ok`.
pub struct CompileResult {
    pub ok: bool,
    pub log: String,
    pub stage: Option<TranslatedStage>,
}

fn failure(log: String) -> CompileResult {
    CompileResult { ok: false, log, stage: None }
}

fn ext_on(ext: &IndexMap<String, String>, name: &str) -> bool {
    matches!(ext.get(name).map(|s| s.as_str()), Some("enable" | "require" | "warn"))
}

/// Parser options of a preprocessed source.
fn parse_options(pp: &PreprocessResult, pack420: bool, compat: bool) -> ParseOptions {
    let es = pp.profile.as_deref() == Some("es");
    let on = |e: &str| !es && ext_on(&pp.extensions, e);
    let gs4 = on("GL_ARB_geometry_shader4") || on("GL_EXT_geometry_shader4");
    ParseOptions {
        any_qualifier_order: !es && pack420,
        desktop_version: if es { None } else { Some(pp.version as u32) },
        es_version: if es { Some(pp.version as u32) } else { None },
        gpu_shader4: on("GL_EXT_gpu_shader4"),
        varying_in_out: on("GL_EXT_gpu_shader4") || gs4,
        es_layout_qualifier: es && ext_on(&pp.extensions, "GL_EXT_shader_framebuffer_fetch_non_coherent"),
        type_names: if compat { Some(COMPAT_STRUCT_NAMES.iter().map(|s| s.to_string()).collect()) } else { None },
    }
}

/// `#extension GL_ARB_compatibility` enabled: the compatibility built-ins in a `#version 150+` (core) shader.
fn arb_compatibility(ext: &IndexMap<String, String>) -> bool {
    ext_on(ext, "GL_ARB_compatibility")
}

static RE_STDGL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^STDGL\s+invariant\s*\(\s*all\s*\)").unwrap());
static RE_VERTICES_IN: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\bgl_VerticesIn\b").unwrap());

/// The matches of `[A-Za-z_][A-Za-z0-9_]*` in `code` (leftmost, longest, not overlapping).
fn ident_words(code: &str) -> impl Iterator<Item = &str> {
    let b = code.as_bytes();
    let mut i = 0;
    std::iter::from_fn(move || {
        while i < b.len() && !(b[i].is_ascii_alphabetic() || b[i] == b'_') {
            i += 1;
        }
        if i == b.len() {
            return None;
        }
        let start = i;
        while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
            i += 1;
        }
        Some(&code[start..i])
    })
}

fn identifiers(code: &str) -> Rc<IndexSet<String>> {
    let mut set: IndexSet<String> = IndexSet::new();
    add_identifiers(&mut set, code);
    Rc::new(set)
}

/// Inserts the identifiers of `code` in order of first appearance (a word seen before costs no allocation).
fn add_identifiers(set: &mut IndexSet<String>, code: &str) {
    for m in ident_words(code) {
        if !set.contains(m) {
            set.insert(m.to_string());
        }
    }
}

fn preprocess_source(source: &str, opts: &TranslateOptions) -> PreprocessResult {
    preprocess(
        source,
        &PreprocessOptions {
            defines: opts.defines.clone(),
            default_es: opts.default_es,
            es_only: opts.es_only,
            max_identifier_length: opts.max_identifier_length,
            es_extensions: opts.es_extensions.clone(),
            include: opts.include.as_deref(),
        },
    )
}

/// The `catch` of the TS compile functions: `ERROR: 0:<line>: <message>` / `ERROR: 0:0: internal compiler error: <message>`.
fn error_line(err: &CompileError) -> String {
    if err.internal {
        format!("ERROR: 0:0: internal compiler error: {}", err.message)
    } else {
        format!("ERROR: 0:{}: {}", err.line, err.message)
    }
}

/// Preprocess, parse and translate a GLSL shader. Never fails: errors are in `log`.
pub fn compile_glsl(source: &str, stage: ShaderStage, opts: &TranslateOptions) -> CompileResult {
    without_hoist_on_failure(opts, |o| compile_glsl_plain(source, stage, o))
}

/// With `features.hoist_texture_calls`, a compilation that fails is made again without the rewrite, so that errors (and
/// anything the rewrite would get wrong) are reported exactly as without it.
fn without_hoist_on_failure(opts: &TranslateOptions, f: impl Fn(&TranslateOptions) -> CompileResult) -> CompileResult {
    let r = f(opts);
    if r.ok || !opts.features.hoist_texture_calls {
        return r;
    }
    let mut o = opts.clone();
    o.features.hoist_texture_calls = false;
    f(&o)
}

/// The rewrite of [`super::hoist_calls`] when the options enable it.
fn hoisted(units: Vec<Rc<TranslationUnit>>, idents: &IndexSet<String>, opts: &TranslateOptions) -> Vec<Rc<TranslationUnit>> {
    if !opts.features.hoist_texture_calls {
        return units;
    }
    super::hoist_calls::hoist_texture_calls(&units, idents).unwrap_or(units)
}

fn compile_glsl_plain(source: &str, stage: ShaderStage, opts: &TranslateOptions) -> CompileResult {
    let r = compile_glsl_once(source, stage, opts);
    // ARB_geometry_shader4: gl_VerticesIn is a constant of the input primitive, which a shader compiled alone does not
    // know yet (program parameter): constant expressions of it (array sizes, sampler indices, texel offsets) only fail
    // the compilation when they fail for every primitive; the link checks them with the program's (GLSL 1.30 piglit
    // arb_geometry_shader4 verticesin-const-expression).
    if !r.ok && stage == ShaderStage::Geometry && opts.geometry4.is_none() && opts.geometry4_vertices_in.is_none() && RE_VERTICES_IN.is_match(source) {
        for n in [4, 3, 2, 1] {
            let mut o = opts.clone();
            o.geometry4_vertices_in = Some(n);
            let alt = compile_glsl_once(source, stage, &o);
            if alt.ok {
                return alt;
            }
        }
    }
    r
}

fn compile_glsl_once(source: &str, stage: ShaderStage, opts: &TranslateOptions) -> CompileResult {
    let pp = preprocess_source(source, opts);
    if !pp.errors.is_empty() {
        return failure(pp.errors.join("\n"));
    }
    let es = pp.profile.as_deref() == Some("es");
    let es_version = if es { pp.version } else { 0 };
    let mut warnings: Vec<String> = pp.warnings.clone();
    // Compatibility built-ins: GLSL 1.10-1.40 (ARB_compatibility) and `#version 150+ compatibility` in a compatibility context.
    let compat = opts.compatibility
        && es_version == 0
        && (pp.version <= 140 || pp.profile.as_deref() == Some("compatibility") || arb_compatibility(&pp.extensions));
    if pp.version < 140 && pp.version != 110 && es_version == 0 && !compat {
        warnings.push(format!("WARNING: 0:1: GLSL version {} treated as 460 core", pp.version));
    }
    if es_version >= 300 && stage == ShaderStage::Fragment && pp.pragmas.iter().any(|p| RE_STDGL.is_match(p)) {
        return failure("ERROR: 0:0: #pragma STDGL invariant(all) is not allowed in an ESSL 3.00 fragment shader".to_string());
    }
    let pack420 = pp.version >= 420 || ext_on(&pp.extensions, "GL_ARB_shading_language_420pack");
    let unit = match parse(&pp.code, &parse_options(&pp, pack420, compat)) {
        Ok(u) => Rc::new(u),
        Err(err) => {
            warnings.push(error_line(&err));
            return failure(warnings.join("\n"));
        }
    };
    let idents = identifiers(&pp.code);
    let unit = hoisted(vec![unit], &idents, opts).pop().expect("unit");
    let mut tr = Translator::new(stage, idents.clone(), opts.clone());
    tr.source_idents = Some(idents);
    tr.es_version = es_version;
    tr.compat = compat;
    tr.glsl_extensions = pp.extensions.clone();
    if es_version == 0 {
        for (ext, behavior) in &pp.extensions {
            if behavior != "disable" {
                tr.desktop_extensions.insert(ext.clone());
            }
        }
    }
    for (ext, behavior) in &pp.extensions {
        if behavior != "disable" && opts.es_extensions.as_ref().is_some_and(|l| l.contains(ext)) {
            tr.es_ext_enabled.insert(ext.clone());
        }
    }
    // GL_ANDROID_extension_pack_es31a enables the shading language extensions of the pack.
    if tr.es_ext_enabled.contains("GL_ANDROID_extension_pack_es31a") {
        for e in ESSL320_CORE_EXTENSIONS {
            tr.es_ext_enabled.insert(e.to_string());
        }
    }
    tr.cull_distance_ext = ext_on(&pp.extensions, "GL_ARB_cull_distance");
    // GLSL 1.10 (desktop) has no implicit type conversions.
    // GL_MESA_shader_integer_functions (a subset of GL_ARB_gpu_shader5): implicit int -> uint conversions too.
    let gs5 = ["GL_ARB_gpu_shader5", "GL_MESA_shader_integer_functions"].iter().any(|x| ext_on(&pp.extensions, x));
    // ESSL has no implicit conversions (ESSL 3.20 section 4.1.10) unless GL_EXT_shader_implicit_conversions is enabled.
    let es_implicit = es_version != 0 && tr.es_ext_enabled.contains("GL_EXT_shader_implicit_conversions");
    set_implicit_conversions(
        if es_version != 0 { es_implicit } else { pp.version >= 120 },
        if es_version != 0 { es_implicit } else { pp.version >= 400 || gs5 },
    );
    let uniform_outs = if stage == ShaderStage::Vertex { super::uniform_values::instance_uniform_outputs(&[&unit]) } else { IndexSet::new() };
    let result = tr.translate(unit, pp.version);
    set_implicit_conversions(true, true);
    match result {
        Ok(mut result) => {
            result.instance_uniform_outputs = uniform_outs;
            result.warnings.splice(0..0, warnings);
            CompileResult { ok: true, log: result.warnings.join("\n"), stage: Some(result) }
        }
        Err(err) => {
            warnings.push(error_line(&err));
            failure(warnings.join("\n"))
        }
    }
}

/// Preprocess, parse and translate several shader objects of one stage as one stage of a program (the
/// link-time combination of compilation units). Never fails; errors are link errors.
pub fn compile_glsl_units(sources: &[String], stage: ShaderStage, opts: &TranslateOptions) -> CompileResult {
    if sources.len() == 1 {
        return compile_glsl(&sources[0], stage, opts);
    }
    without_hoist_on_failure(opts, |o| compile_glsl_units_plain(sources, stage, o))
}

fn compile_glsl_units_plain(sources: &[String], stage: ShaderStage, opts: &TranslateOptions) -> CompileResult {
    let mut units: Vec<Rc<TranslationUnit>> = Vec::new();
    let mut idents: IndexSet<String> = IndexSet::new();
    let mut version = 0;
    let mut es_version = 0;
    let mut es_ext: IndexSet<String> = IndexSet::new();
    let mut glsl_ext: IndexMap<String, String> = IndexMap::new();
    let mut compat = false;
    for source in sources {
        let pp = preprocess_source(source, opts);
        if !pp.errors.is_empty() {
            return failure(pp.errors.join("\n"));
        }
        let is_es = pp.profile.as_deref() == Some("es");
        if opts.compatibility && !is_es && (pp.version <= 140 || pp.profile.as_deref() == Some("compatibility") || arb_compatibility(&pp.extensions)) {
            compat = true;
        }
        let es = if is_es { pp.version } else { 0 };
        if !units.is_empty() && (es != 0) != (es_version != 0) {
            return failure("ERROR: 0:0: cannot link OpenGL ES and desktop GLSL shaders of the same stage".to_string());
        }
        if es != 0 && !units.is_empty() && es != es_version {
            return failure("ERROR: 0:0: ESSL shaders of the same stage must have the same version".to_string());
        }
        es_version = es;
        version = version.max(pp.version);
        for (ext, behavior) in &pp.extensions {
            if behavior != "disable" && opts.es_extensions.as_ref().is_some_and(|l| l.contains(ext)) {
                es_ext.insert(ext.clone());
            }
            if !glsl_ext.contains_key(ext) || behavior != "disable" {
                glsl_ext.insert(ext.clone(), behavior.clone());
            }
        }
        let pack420 = pp.version >= 420 || ext_on(&pp.extensions, "GL_ARB_shading_language_420pack");
        match parse(&pp.code, &parse_options(&pp, pack420, opts.compatibility)) {
            Ok(u) => units.push(Rc::new(u)),
            Err(err) => return failure(error_line(&err)),
        }
        add_identifiers(&mut idents, &pp.code);
    }
    let idents = Rc::new(idents);
    let units = hoisted(units, &idents, opts);
    let mut tr = Translator::new(stage, idents.clone(), opts.clone());
    tr.source_idents = Some(idents);
    tr.es_version = es_version;
    tr.compat = compat;
    tr.glsl_extensions = glsl_ext.clone();
    if es_version == 0 {
        for (ext, behavior) in &glsl_ext {
            if behavior != "disable" {
                tr.desktop_extensions.insert(ext.clone());
            }
        }
    }
    for e in &es_ext {
        tr.es_ext_enabled.insert(e.clone());
    }
    if tr.es_ext_enabled.contains("GL_ANDROID_extension_pack_es31a") {
        for e in ESSL320_CORE_EXTENSIONS {
            tr.es_ext_enabled.insert(e.to_string());
        }
    }
    let gs5 = ["GL_ARB_gpu_shader5", "GL_MESA_shader_integer_functions"].iter().any(|x| ext_on(&glsl_ext, x));
    let es_implicit = es_version != 0 && tr.es_ext_enabled.contains("GL_EXT_shader_implicit_conversions");
    set_implicit_conversions(
        if es_version != 0 { es_implicit } else { version >= 120 },
        if es_version != 0 { es_implicit } else { version >= 400 || gs5 },
    );
    let uniform_outs = if stage == ShaderStage::Vertex {
        super::uniform_values::instance_uniform_outputs(&units.iter().map(|u| &**u).collect::<Vec<_>>())
    } else {
        IndexSet::new()
    };
    let result = tr.translate_units(units, version);
    set_implicit_conversions(true, true);
    match result {
        Ok(mut result) => {
            result.instance_uniform_outputs = uniform_outs;
            CompileResult { ok: true, log: result.warnings.join("\n"), stage: Some(result) }
        }
        Err(err) => failure(error_line(&err)),
    }
}
