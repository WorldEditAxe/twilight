//! Shaders: create, source, compile, query, and the GLSL options shared by every compile.
//!
//! Ports `src/gl/programs/shaders.ts` and `src/gl/programs/compile-threads.ts`. gl-shader values (`TranslateOptions`
//! holds `Rc`s) never leave the share lock, so the context keeps only plain data ([`GlslSettings`]) from which
//! the options are built inside the lock.

use std::collections::HashMap;

use gl_shader::preprocessor::GLSL_EXTENSION_MACROS;
use gl_shader::translator::stage_types::{IncludeResolver, TranslateFeatures, TranslateOptions};
use gl_shader::translator::compile_glsl;
use gpu::Feature;
use indexmap::IndexMap;

use super::include::{include_resolver, IncludeEnv};
use super::{Locked, Shader, ShaderOrProgram};
use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult, Profile};

/// GLSL compile settings for embedders: e.g. an OpenGL ES / WebGL layer sets `default_es` (sources without
/// `#version` are ESSL 1.00), `max_identifier_length` and validation hooks for its own restrictions (TS
/// `glslCompileOptions`).
// The TS `hooks` (GlslValidationHooks, `Rc` closures) cannot live in the context: the WebGL-style ES checks that
// are not expressed by the fields below (`default_es`, `es_only`, `max_identifier_length`, `es_extensions`) belong to
// the WebGL front end, which validates sources before they reach `glShaderSource`.
#[derive(Clone, Debug, Default)]
pub struct GlslCompileOptions {
    pub default_es: bool,
    pub es_only: bool,
    pub default_block_layout: Option<String>,
    /// Reject identifiers longer than this (0: no limit).
    pub max_identifier_length: usize,
    /// ESSL extensions `#extension` accepts in ESSL sources (None: the translator's default / the desktop list).
    pub es_extensions: Option<Vec<String>>,
}

/// The macros predefined in every shader (TS `glslExtensionMacros`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExtensionMacros {
    /// The translator's list (`GLSL_EXTENSION_MACROS`) plus the device-dependent extensions.
    Default,
    /// An embedder's own list (an ES context has none).
    Custom(Vec<String>),
}

/// The GLSL settings a profile starts with (TS: field initializers and the `nativeES` branch of the GL46
/// constructor).
pub(crate) fn profile_defaults(native_es: bool) -> (GlslCompileOptions, ExtensionMacros) {
    if native_es {
        // OpenGL ES: shaders are ESSL (no #version: ESSL 1.00) with the ES extension set; ESSL 3.00 section 3.8 caps
        // identifiers at 1024 characters.
        let o = GlslCompileOptions {
            default_es: true,
            es_only: true,
            es_extensions: Some(ES_GLSL_EXTENSIONS.iter().map(|s| s.to_string()).collect()),
            max_identifier_length: 1024,
            ..Default::default()
        };
        (o, ExtensionMacros::Custom(Vec::new()))
    } else {
        (GlslCompileOptions::default(), ExtensionMacros::Default)
    }
}

impl Context {
    /// Allow a context to use binary16 emulation even on a device with native f16.
    pub fn set_shader_f16_enabled(&mut self, enabled: bool) {
        self.programs.shader_f16_enabled = enabled;
    }
    /// The embedder's GLSL compile settings of the TS `glslCompileOptions` / `glslExtensionMacros` (the wasm facade's
    /// `setShaderCompileOptions`), from `key=value;...` text: `defaultES`, `esOnly` (0 / 1), `maxIdentifierLength`
    /// (number, 0: no limit), `defaultBlockLayout` (`std140`, `std430`, `shared`, `packed` or empty: none),
    /// `extensionMacros` (`default`, or a comma separated list: no macro beyond it), `esExtensions` (`default`: the
    /// translator's list, or a comma separated list). Keys that are absent get the TS defaults of an embedder that
    /// passes the option object (false / 0 / none / `default`). Returns false for an unknown key or a bad value.
    pub fn set_glsl_options(&mut self, text: &str) -> bool {
        let mut o = GlslCompileOptions::default();
        let mut macros = ExtensionMacros::Default;
        for item in text.split(';').filter(|s| !s.is_empty()) {
            let Some((k, v)) = item.split_once('=') else { return false };
            let flag = || -> Option<bool> {
                match v {
                    "0" | "false" => Some(false),
                    "1" | "true" => Some(true),
                    _ => None,
                }
            };
            let list = |v: &str| -> Vec<String> { v.split(',').filter(|s| !s.is_empty()).map(str::to_string).collect() };
            match k {
                "defaultES" => match flag() {
                    Some(b) => o.default_es = b,
                    None => return false,
                },
                "esOnly" => match flag() {
                    Some(b) => o.es_only = b,
                    None => return false,
                },
                "maxIdentifierLength" => match v.parse::<usize>() {
                    Ok(n) => o.max_identifier_length = n,
                    Err(_) => return false,
                },
                "defaultBlockLayout" => o.default_block_layout = (!v.is_empty()).then(|| v.to_string()),
                "extensionMacros" => macros = if v == "default" { ExtensionMacros::Default } else { ExtensionMacros::Custom(list(v)) },
                "esExtensions" => o.es_extensions = (v != "default").then(|| list(v)),
                _ => return false,
            }
        }
        self.programs.glsl_compile_options = o;
        self.programs.glsl_extension_macros = macros;
        true
    }

    /// `glslConstantOverrides[name] = value` (a GLSL built-in constant such as `gl_MaxDrawBuffers`).
    pub fn set_glsl_constant_override(&mut self, name: &str, value: i64) {
        self.programs.glsl_constant_overrides.insert(name.to_string(), value);
    }
}

/// Plain-data snapshot of [`Context::glsl_options`]: everything every GLSL / SPIR-V compile of the context
/// shares. `Send`; [`GlslSettings::options`] builds the (non-`Send`) `TranslateOptions` inside the share lock.
#[derive(Clone, Debug)]
pub struct GlslSettings {
    pub compile: GlslCompileOptions,
    /// The ESSL extension list (`compile.es_extensions`, or the list of a desktop context for ESSL sources).
    pub es_extensions: Option<Vec<String>>,
    pub features: TranslateFeatures,
    /// Built-in constants (glGet limits, overridden by the embedder's).
    pub constants: HashMap<String, i64>,
    /// Predefined macros, each defined as `1`.
    pub defines: Vec<String>,
    /// Compatibility profile context (compatibility built-ins; TS `GL46Compat.glslOptions`).
    pub compatibility: bool,
}

impl GlslSettings {
    /// The translator options (TS `glslOptions()` result), with the #include resolver of the shader.
    pub fn options(&self, include: Option<IncludeResolver>) -> TranslateOptions {
        let mut defines: IndexMap<String, String> = IndexMap::new();
        for d in &self.defines {
            defines.insert(d.clone(), "1".to_string());
        }
        TranslateOptions {
            defines,
            include,
            features: self.features,
            constants: Some(self.constants.clone()),
            default_es: self.compile.default_es,
            es_only: self.compile.es_only,
            default_block_layout: self.compile.default_block_layout.clone(),
            es_extensions: self.es_extensions.clone(),
            max_identifier_length: self.compile.max_identifier_length,
            compatibility: self.compatibility,
            ..Default::default()
        }
    }
}

/// Whether the translator hoists texture-reading calls out of non-uniform branches (`TranslateFeatures::hoist_texture_calls`),
/// a driver workaround as the vendor workarounds of Dawn and the browsers: on NVIDIA adapters, whose Vulkan driver (610.57)
/// loses the device on shaders that read a texture in a function called in a non-uniform branch and again after it.
/// `TWILIGHT_HOIST_TEXTURE_CALLS=1` / `=0` forces it on / off.
pub(crate) fn hoist_texture_calls(info: &gpu::AdapterInfo) -> bool {
    static FORCED: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("TWILIGHT_HOIST_TEXTURE_CALLS").ok().as_deref().map(str::trim) {
        Some("1") => Some(true),
        Some("0") => Some(false),
        _ => None,
    });
    forced.unwrap_or_else(|| {
        let nvidia = |s: &str| s.to_ascii_lowercase().contains("nvidia");
        nvidia(&info.vendor) || nvidia(&info.description)
    })
}

impl Context {
    /// `Number(getParameter(pname))` for the integer limits (0 when the pname is not a number, as `Number(null)`).
    pub(crate) fn get_limit(&mut self, pname: GLenum) -> i64 {
        match self.get(pname) {
            Ok(v) if v.len() == 1 => {
                let mut o = [0i64];
                v.write_i64(&mut o);
                o[0]
            }
            _ => 0,
        }
    }

    /// GLSL extensions that depend on device features (TS `deviceGlslExtensions`).
    // The subgroup size comes from the adapter info (32 when it reports none, as the TS).
    fn device_glsl_extensions(&self) -> Vec<String> {
        let subgroups = self.subgroup_size() != 0;
        let mut v = Vec::new();
        if self.subgroup_ballot() {
            v.push("GL_ARB_shader_ballot".to_string());
        }
        // Half floats are WGSL f16 ('shader-f16'), else f32 rounded to binary16 after each operation.
        v.push("GL_AMD_gpu_shader_half_float".to_string());
        if subgroups {
            v.extend(gl_shader::subgroup::subgroup_extensions());
            v.push(gl_shader::subgroup::PARTITIONED_EXTENSION.to_string());
        }
        v
    }

    /// TS `glslOptions()`: the options shared by every compile (enabled features, built-in constants matching
    /// glGet*, overrides, extension macros) as plain data.
    pub fn glsl_options(&mut self) -> GlslSettings {
        if self.programs.builtin_constant_cache.is_none() {
            let mut c: HashMap<String, i64> = HashMap::new();
            for (name, pname, div) in BUILTIN_CONSTANT_PNAMES {
                // (TS: only values that are numbers; booleans and failures are skipped.)
                if let Ok(v) = self.get(*pname) {
                    if !v.is_empty() && !matches!(v.as_slice()[0], crate::Value::Bool(_)) {
                        let mut o = [0i64];
                        v.write_i64(&mut o);
                        c.insert((*name).to_string(), if *div > 1 { o[0].div_euclid(i64::from(*div)) } else { o[0] });
                    }
                }
            }
            let l = self.adapter.limits().clone();
            for (a, v) in ["X", "Y", "Z"].iter().zip([l.max_compute_workgroup_size_x, l.max_compute_workgroup_size_y, l.max_compute_workgroup_size_z]) {
                c.insert(format!("gl_MaxComputeWorkGroupSize{a}"), (v as i64).max(1024));
            }
            for a in ["X", "Y", "Z"] {
                c.insert(format!("gl_MaxComputeWorkGroupCount{a}"), l.max_compute_workgroups_per_dimension as i64);
            }
            // Binding point limits for layout(binding) checks (not GLSL-visible names).
            let n = self.get_limit(GL_MAX_UNIFORM_BUFFER_BINDINGS);
            c.insert("_maxUniformBufferBindings".into(), n);
            let n = self.get_limit(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS);
            c.insert("_maxShaderStorageBufferBindings".into(), n);
            let n = self.get_limit(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS);
            c.insert("_maxComputeWorkGroupInvocations".into(), n);
            let n = self.get_limit(GL_MAX_COMPUTE_SHARED_MEMORY_SIZE);
            c.insert("_maxComputeSharedMemorySize".into(), n);
            self.programs.builtin_constant_cache = Some(c);
        }
        let o = self.programs.glsl_compile_options.clone();
        let f = self.adapter.features();
        let features = TranslateFeatures {
            clip_distances: f.has(Feature::ClipDistances),
            dual_source_blending: f.has(Feature::DualSourceBlending),
            hand_seamless_cubes: !f.has(Feature::Float32Filterable),
            no_subgroups: !f.has(Feature::Subgroups),
            primitive_index: f.has(Feature::PrimitiveIndex),
            storage_tier1: f.has(Feature::TextureFormatsTier1),
            storage_tier2: f.has(Feature::TextureFormatsTier2),
            shader_f16: Some(self.programs.shader_f16_enabled && f.has(Feature::ShaderF16)),
            hoist_texture_calls: hoist_texture_calls(self.adapter.info()),
            ..Default::default()
        };
        let mut constants = self.programs.builtin_constant_cache.clone().unwrap_or_default();
        for (k, v) in &self.programs.glsl_constant_overrides {
            constants.insert(k.clone(), *v);
        }
        let compat = self.attribs.profile == Profile::Compatibility;
        let mut defines: Vec<String> = match &self.programs.glsl_extension_macros {
            ExtensionMacros::Default => GLSL_EXTENSION_MACROS.iter().map(|s| s.to_string()).chain(self.device_glsl_extensions()).collect(),
            ExtensionMacros::Custom(v) => v.clone(),
        };
        // GL_ARB_compatibility: compatibility contexts only (it enables the compatibility built-ins in GLSL 1.50+).
        if compat && !defines.is_empty() {
            defines.push("GL_ARB_compatibility".to_string());
        }
        if compat {
            defines.push("GL_ARB_shader_texture_lod".to_string());
        }
        // ESSL shaders on the desktop context (ARB_ES3_1/ES3_2_compatibility) may use the ES extensions whose
        // functionality GL 4.6 has; an ES/WebGL layer (default_es) declares its own list.
        let es_extensions = o
            .es_extensions
            .clone()
            .or_else(|| if o.default_es { None } else { Some(ESSL_EXTENSIONS.iter().map(|s| s.to_string()).collect()) });
        GlslSettings { compile: o, es_extensions, features, constants, defines, compatibility: compat }
    }

    /// `glCreateShader`.
    pub fn create_shader(&mut self, ty: GLenum) -> GlResult<u32> {
        let Some(shader) = Shader::new(0, ty) else {
            return Err(GlError::invalid_enum("glCreateShader: invalid type"));
        };
        let share = self.share_ref();
        let mut t = share.lock();
        let name = t.shaders_and_programs.gen_names(1)[0];
        t.shaders_and_programs.insert(name, ShaderOrProgram::Shader(Shader { name, ..shader }));
        Ok(name)
    }

    /// `glDeleteShader`: deleted at once unless attached to a program (then when it is detached).
    pub fn delete_shader(&mut self, shader: u32) -> GlResult<()> {
        if shader == 0 {
            return Ok(());
        }
        let share = self.share_ref();
        let mut t = share.lock();
        let s = t.shader_mut(shader, "glDeleteShader")?;
        s.delete_pending = true;
        if s.attached_count == 0 {
            t.shaders_and_programs.remove(shader);
        }
        Ok(())
    }

    /// `glIsShader`.
    pub fn is_shader(&self, name: u32) -> bool {
        let share = self.share_ref();
        let t = share.lock();
        matches!(t.shaders_and_programs.get(name), Some(ShaderOrProgram::Shader(_)))
    }

    /// `glShaderSource`: `parts` are the source strings with the C `length` array already applied.
    /// The errors of `glShaderSource` that do not depend on the strings (checked before they are read: tests
    /// pass bad pointers with invalid arguments).
    pub fn shader_source_check(&mut self, shader: u32, count: i32) -> GlResult<()> {
        let share = self.share_ref();
        let mut t = share.lock();
        t.shader_mut(shader, "glShaderSource")?;
        if count < 0 {
            return Err(GlError::invalid_value("glShaderSource: count < 0"));
        }
        Ok(())
    }

    pub fn shader_source(&mut self, shader: u32, count: i32, parts: &[String]) -> GlResult<()> {
        let share = self.share_ref();
        let mut t = share.lock();
        let s = t.shader_mut(shader, "glShaderSource")?;
        if count < 0 {
            return Err(GlError::invalid_value("glShaderSource: count < 0"));
        }
        s.source = parts.concat();
        s.spirv = None; // clearSpirv
        Ok(())
    }

    /// `glGetShaderSource`.
    pub fn get_shader_source(&mut self, shader: u32) -> GlResult<String> {
        let share = self.share_ref();
        let t = share.lock();
        Ok(t.shader(shader, "glGetShaderSource")?.source.clone())
    }

    /// `glCompileShader`.
    pub fn compile_shader(&mut self, shader: u32) -> GlResult<()> {
        // EXT_mesh_shader: mesh / task shaders and the fragment shaders of mesh pipelines.
        if let Some(r) = self.mesh_compile_shader(shader) {
            return r;
        }
        self.compile_shader_base(shader)
    }

    /// `glCompileShader` without the mesh shader handling.
    pub(crate) fn compile_shader_base(&mut self, shader: u32) -> GlResult<()> {
        {
            let share = self.share_ref();
            let t = share.lock();
            let s = t.shader(shader, "glCompileShader")?;
            if s.spirv.is_some() {
                // GL 4.6 section 7.2: CompileShader on a shader whose SPIR_V_BINARY is TRUE.
                return Err(GlError::invalid_operation("glCompileShader: the shader has a SPIR-V binary (use glSpecializeShader)"));
            }
        }
        self.compile_into(shader, Vec::new())
    }

    /// TS `compileInto`: compiles the source with the context's options, with `include_paths` as the search paths of
    /// `#include` (glCompileShaderIncludeARB).
    pub(crate) fn compile_into(&mut self, shader: u32, include_paths: Vec<Vec<String>>) -> GlResult<()> {
        let settings = self.glsl_options();
        // Linking translates the compiled source again: with the named strings of this compile.
        let env = IncludeEnv { search_paths: include_paths, strings: self.programs.named_strings.clone() };
        let share = self.share_ref();
        let mut t = share.lock();
        let s = t.shader_mut(shader, "glCompileShader")?;
        if crate::trace::on() {
            eprintln!("Twilight: compile start shader={} stage={:?} bytes={}", shader, s.stage, s.source.len());
        }
        let r = crate::compile_stack::on_compiler_stack(|| compile_glsl(&s.source, s.stage, &settings.options(Some(include_resolver(env.clone())))));
        if crate::trace::on() {
            eprintln!("Twilight: compile end shader={} ok={} body={}", shader, r.ok, r.stage.as_ref().map_or(0, |x| x.body.len()));
        }
        s.include = Some(env);
        s.compile_status = r.ok;
        s.compiled = r.stage.map(|st| Locked::new(std::rc::Rc::new(st)));
        s.compiled_source = s.source.clone();
        s.info_log = if r.log.is_empty() { String::new() } else { format!("{}\n", r.log) };
        Ok(())
    }

    /// `glGetShaderiv`.
    pub fn get_shader_iv(&mut self, shader: u32, pname: GLenum) -> GlResult<i32> {
        let share = self.share_ref();
        let t = share.lock();
        let s = t.shader(shader, "glGetShaderiv")?;
        Ok(match pname {
            GL_SHADER_TYPE => s.ty as i32,
            GL_DELETE_STATUS => i32::from(s.delete_pending),
            GL_COMPILE_STATUS => i32::from(s.compile_status),
            // KHR_parallel_shader_compile: compilation is synchronous, so it is always complete.
            GL_COMPLETION_STATUS_KHR => 1,
            GL_INFO_LOG_LENGTH => log_length(&s.info_log),
            GL_SHADER_SOURCE_LENGTH => log_length(&s.source),
            GL_SPIR_V_BINARY => i32::from(s.spirv.is_some()),
            _ => return Err(GlError::invalid_enum("glGetShaderiv: invalid pname")),
        })
    }

    /// `glGetShaderInfoLog`.
    pub fn get_shader_info_log(&mut self, shader: u32) -> GlResult<String> {
        let share = self.share_ref();
        let t = share.lock();
        Ok(t.shader(shader, "glGetShaderInfoLog")?.info_log.clone())
    }

    /// `glGetShaderPrecisionFormat`: (range, precision).
    pub fn get_shader_precision_format(&mut self, shadertype: GLenum, precisiontype: GLenum) -> GlResult<([i32; 2], i32)> {
        if shadertype != GL_VERTEX_SHADER && shadertype != GL_FRAGMENT_SHADER {
            return Err(GlError::invalid_enum("glGetShaderPrecisionFormat: invalid shader type"));
        }
        if !(GL_LOW_FLOAT..=GL_HIGH_INT).contains(&precisiontype) {
            return Err(GlError::invalid_enum("glGetShaderPrecisionFormat: invalid precision type"));
        }
        if (GL_LOW_INT..=GL_HIGH_INT).contains(&precisiontype) {
            return Ok(([31, 30], 0));
        }
        Ok(([127, 127], 23))
    }

    /// `glMaxShaderCompilerThreadsKHR` / `ARB` (KHR_parallel_shader_compile; compilation is synchronous).
    pub fn max_shader_compiler_threads(&mut self, count: u32) {
        self.programs.max_shader_compiler_threads = count as i32;
    }
}

/// `GL_INFO_LOG_LENGTH` / `GL_SHADER_SOURCE_LENGTH`: the length with the terminator, 0 for an empty string.
pub(crate) fn log_length(s: &str) -> i32 {
    if s.is_empty() {
        0
    } else {
        s.len() as i32 + 1
    }
}

/// GLSL built-in constants and the glGet pname each must agree with (component counts divided by the last
/// element).
pub(super) const BUILTIN_CONSTANT_PNAMES: &[(&str, GLenum, u32)] = &[
    ("gl_MaxVertexAttribs", GL_MAX_VERTEX_ATTRIBS, 1),
    ("gl_MaxVertexUniformVectors", GL_MAX_VERTEX_UNIFORM_VECTORS, 1),
    ("gl_MaxFragmentUniformVectors", GL_MAX_FRAGMENT_UNIFORM_VECTORS, 1),
    ("gl_MaxVertexUniformComponents", GL_MAX_VERTEX_UNIFORM_COMPONENTS, 1),
    ("gl_MaxFragmentUniformComponents", GL_MAX_FRAGMENT_UNIFORM_COMPONENTS, 1),
    ("gl_MaxComputeUniformComponents", GL_MAX_COMPUTE_UNIFORM_COMPONENTS, 1),
    ("gl_MaxVaryingComponents", GL_MAX_VARYING_COMPONENTS, 1),
    ("gl_MaxVaryingFloats", GL_MAX_VARYING_COMPONENTS, 1),
    ("gl_MaxVaryingVectors", GL_MAX_VARYING_VECTORS, 1),
    ("gl_MaxVertexOutputComponents", GL_MAX_VERTEX_OUTPUT_COMPONENTS, 1),
    ("gl_MaxFragmentInputComponents", GL_MAX_FRAGMENT_INPUT_COMPONENTS, 1),
    ("gl_MaxVertexOutputVectors", GL_MAX_VERTEX_OUTPUT_COMPONENTS, 4),
    ("gl_MaxFragmentInputVectors", GL_MAX_FRAGMENT_INPUT_COMPONENTS, 4),
    ("gl_MaxTextureImageUnits", GL_MAX_TEXTURE_IMAGE_UNITS, 1),
    ("gl_MaxVertexTextureImageUnits", GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS, 1),
    ("gl_MaxCombinedTextureImageUnits", GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS, 1),
    ("gl_MaxComputeTextureImageUnits", GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS, 1),
    ("gl_MaxGeometryTextureImageUnits", GL_MAX_GEOMETRY_TEXTURE_IMAGE_UNITS, 1),
    ("gl_MaxTessControlTextureImageUnits", GL_MAX_TESS_CONTROL_TEXTURE_IMAGE_UNITS, 1),
    ("gl_MaxTessEvaluationTextureImageUnits", GL_MAX_TESS_EVALUATION_TEXTURE_IMAGE_UNITS, 1),
    ("gl_MaxDrawBuffers", GL_MAX_DRAW_BUFFERS, 1),
    ("gl_MaxDualSourceDrawBuffersEXT", GL_MAX_DUAL_SOURCE_DRAW_BUFFERS, 1),
    ("gl_MaxClipDistances", GL_MAX_CLIP_DISTANCES, 1),
    ("gl_MaxCullDistances", GL_MAX_CULL_DISTANCES, 1),
    ("gl_MaxCombinedClipAndCullDistances", GL_MAX_COMBINED_CLIP_AND_CULL_DISTANCES, 1),
    ("gl_MinProgramTexelOffset", GL_MIN_PROGRAM_TEXEL_OFFSET, 1),
    ("gl_MaxProgramTexelOffset", GL_MAX_PROGRAM_TEXEL_OFFSET, 1),
    ("gl_MaxImageUnits", GL_MAX_IMAGE_UNITS, 1),
    ("gl_MaxVertexImageUniforms", GL_MAX_VERTEX_IMAGE_UNIFORMS, 1),
    ("gl_MaxFragmentImageUniforms", GL_MAX_FRAGMENT_IMAGE_UNIFORMS, 1),
    ("gl_MaxComputeImageUniforms", GL_MAX_COMPUTE_IMAGE_UNIFORMS, 1),
    ("gl_MaxCombinedImageUniforms", GL_MAX_COMBINED_IMAGE_UNIFORMS, 1),
    ("gl_MaxAtomicCounterBindings", GL_MAX_ATOMIC_COUNTER_BUFFER_BINDINGS, 1),
    ("gl_MaxSamples", GL_MAX_SAMPLES, 1),
    ("gl_MaxViewports", GL_MAX_VIEWPORTS, 1),
    ("gl_MaxPatchVertices", GL_MAX_PATCH_VERTICES, 1),
    ("gl_MaxTessGenLevel", GL_MAX_TESS_GEN_LEVEL, 1),
    ("gl_MaxTessPatchComponents", GL_MAX_TESS_PATCH_COMPONENTS, 1),
    ("gl_MaxGeometryOutputVertices", GL_MAX_GEOMETRY_OUTPUT_VERTICES, 1),
    ("gl_MaxVertexStreams", GL_MAX_VERTEX_STREAMS, 1),
    ("gl_MaxGeometryTotalOutputComponents", GL_MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS, 1),
    ("gl_MaxGeometryInputComponents", GL_MAX_GEOMETRY_INPUT_COMPONENTS, 1),
    ("gl_MaxGeometryOutputComponents", GL_MAX_GEOMETRY_OUTPUT_COMPONENTS, 1),
    ("gl_MaxTransformFeedbackBuffers", GL_MAX_TRANSFORM_FEEDBACK_BUFFERS, 1),
    ("gl_MaxTransformFeedbackInterleavedComponents", GL_MAX_TRANSFORM_FEEDBACK_INTERLEAVED_COMPONENTS, 1),
    ("gl_MaxTessControlInputComponents", GL_MAX_TESS_CONTROL_INPUT_COMPONENTS, 1),
    ("gl_MaxTessControlOutputComponents", GL_MAX_TESS_CONTROL_OUTPUT_COMPONENTS, 1),
    ("gl_MaxTessControlUniformComponents", GL_MAX_TESS_CONTROL_UNIFORM_COMPONENTS, 1),
    ("gl_MaxTessControlTotalOutputComponents", GL_MAX_TESS_CONTROL_TOTAL_OUTPUT_COMPONENTS, 1),
    ("gl_MaxTessControlImageUniforms", GL_MAX_TESS_CONTROL_IMAGE_UNIFORMS, 1),
    ("gl_MaxTessControlAtomicCounters", GL_MAX_TESS_CONTROL_ATOMIC_COUNTERS, 1),
    ("gl_MaxTessControlAtomicCounterBuffers", GL_MAX_TESS_CONTROL_ATOMIC_COUNTER_BUFFERS, 1),
    ("gl_MaxTessEvaluationInputComponents", GL_MAX_TESS_EVALUATION_INPUT_COMPONENTS, 1),
    ("gl_MaxTessEvaluationOutputComponents", GL_MAX_TESS_EVALUATION_OUTPUT_COMPONENTS, 1),
    ("gl_MaxTessEvaluationUniformComponents", GL_MAX_TESS_EVALUATION_UNIFORM_COMPONENTS, 1),
    ("gl_MaxTessEvaluationImageUniforms", GL_MAX_TESS_EVALUATION_IMAGE_UNIFORMS, 1),
    ("gl_MaxTessEvaluationAtomicCounters", GL_MAX_TESS_EVALUATION_ATOMIC_COUNTERS, 1),
    ("gl_MaxTessEvaluationAtomicCounterBuffers", GL_MAX_TESS_EVALUATION_ATOMIC_COUNTER_BUFFERS, 1),
    ("gl_MaxGeometryUniformComponents", GL_MAX_GEOMETRY_UNIFORM_COMPONENTS, 1),
    ("gl_MaxGeometryVaryingComponents", GL_MAX_GEOMETRY_OUTPUT_COMPONENTS, 1),
    ("gl_MaxGeometryImageUniforms", GL_MAX_GEOMETRY_IMAGE_UNIFORMS, 1),
    ("gl_MaxGeometryAtomicCounters", GL_MAX_GEOMETRY_ATOMIC_COUNTERS, 1),
    ("gl_MaxGeometryAtomicCounterBuffers", GL_MAX_GEOMETRY_ATOMIC_COUNTER_BUFFERS, 1),
    ("gl_MaxVertexAtomicCounters", GL_MAX_VERTEX_ATOMIC_COUNTERS, 1),
    ("gl_MaxVertexAtomicCounterBuffers", GL_MAX_VERTEX_ATOMIC_COUNTER_BUFFERS, 1),
    ("gl_MaxFragmentAtomicCounters", GL_MAX_FRAGMENT_ATOMIC_COUNTERS, 1),
    ("gl_MaxFragmentAtomicCounterBuffers", GL_MAX_FRAGMENT_ATOMIC_COUNTER_BUFFERS, 1),
    ("gl_MaxComputeAtomicCounters", GL_MAX_COMPUTE_ATOMIC_COUNTERS, 1),
    ("gl_MaxComputeAtomicCounterBuffers", GL_MAX_COMPUTE_ATOMIC_COUNTER_BUFFERS, 1),
    ("gl_MaxCombinedAtomicCounters", GL_MAX_COMBINED_ATOMIC_COUNTERS, 1),
    ("gl_MaxCombinedAtomicCounterBuffers", GL_MAX_COMBINED_ATOMIC_COUNTER_BUFFERS, 1),
    ("gl_MaxAtomicCounterBufferSize", GL_MAX_ATOMIC_COUNTER_BUFFER_SIZE, 1),
    ("gl_MaxImageSamples", GL_MAX_IMAGE_SAMPLES, 1),
    ("gl_MaxCombinedShaderOutputResources", GL_MAX_COMBINED_SHADER_OUTPUT_RESOURCES, 1),
    ("gl_MaxCombinedImageUnitsAndFragmentOutputs", GL_MAX_COMBINED_IMAGE_UNITS_AND_FRAGMENT_OUTPUTS, 1),
    ("gl_MaxTransformFeedbackSeparateComponents", GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_COMPONENTS, 1),
];

/// ESSL extensions accepted by #extension in ESSL 3.x shaders of a GL 4.6 context (GL_ARB_ES3_1_compatibility):
/// the ones whose functionality the desktop GLSL translator provides.
const ESSL_EXTENSIONS: &[&str] = &[
    "GL_OES_sample_variables", "GL_OES_shader_image_atomic", "GL_OES_shader_multisample_interpolation", "GL_OES_texture_storage_multisample_2d_array",
    "GL_EXT_geometry_shader", "GL_OES_geometry_shader", "GL_EXT_tessellation_shader", "GL_OES_tessellation_shader",
    "GL_EXT_gpu_shader5", "GL_OES_gpu_shader5", "GL_EXT_shader_io_blocks", "GL_OES_shader_io_blocks",
    "GL_EXT_texture_buffer", "GL_OES_texture_buffer", "GL_EXT_texture_cube_map_array", "GL_OES_texture_cube_map_array",
    "GL_EXT_blend_func_extended", "GL_EXT_conservative_depth",
    "GL_EXT_shader_integer_mix", "GL_EXT_clip_cull_distance", "GL_NV_shader_noperspective_interpolation", "GL_KHR_blend_equation_advanced",
    "GL_OVR_multiview", "GL_OVR_multiview2", "GL_EXT_texture_shadow_lod",
    "GL_EXT_shader_framebuffer_fetch", "GL_EXT_shader_framebuffer_fetch_non_coherent", "GL_ARM_shader_framebuffer_fetch_depth_stencil",
];

/// GLSL ES extensions of a native ES context (#extension names; each defines its macro; TS `ES_GLSL_EXTENSIONS`).
const ES_GLSL_EXTENSIONS: &[&str] = &[
    "GL_OES_sample_variables", "GL_OES_shader_image_atomic", "GL_OES_shader_multisample_interpolation", "GL_OES_texture_storage_multisample_2d_array",
    "GL_EXT_geometry_shader", "GL_OES_geometry_shader", "GL_EXT_geometry_point_size", "GL_OES_geometry_point_size",
    "GL_EXT_tessellation_shader", "GL_OES_tessellation_shader", "GL_EXT_tessellation_point_size", "GL_OES_tessellation_point_size",
    "GL_EXT_gpu_shader5", "GL_OES_gpu_shader5", "GL_EXT_shader_io_blocks", "GL_OES_shader_io_blocks",
    "GL_EXT_texture_buffer", "GL_OES_texture_buffer", "GL_EXT_texture_cube_map_array", "GL_OES_texture_cube_map_array",
    "GL_EXT_primitive_bounding_box", "GL_OES_primitive_bounding_box", "GL_ANDROID_extension_pack_es31a",
    "GL_EXT_blend_func_extended", "GL_EXT_conservative_depth", "GL_EXT_shader_integer_mix", "GL_EXT_clip_cull_distance",
    "GL_NV_shader_noperspective_interpolation", "GL_KHR_blend_equation_advanced", "GL_OVR_multiview", "GL_OVR_multiview2",
    "GL_EXT_texture_shadow_lod", "GL_OES_standard_derivatives", "GL_EXT_shadow_samplers", "GL_EXT_frag_depth", "GL_EXT_shader_texture_lod",
    "GL_EXT_draw_buffers", "GL_EXT_shader_non_constant_global_initializers", "GL_EXT_shader_implicit_conversions", "GL_OES_texture_3D",
    "GL_EXT_shader_framebuffer_fetch", "GL_EXT_shader_framebuffer_fetch_non_coherent", "GL_ARM_shader_framebuffer_fetch_depth_stencil",
    "GL_OES_viewport_array", "GL_EXT_fragment_shading_rate", "GL_EXT_shader_group_vote",
    "GL_EXT_draw_instanced", "GL_EXT_separate_shader_objects", "GL_EXT_shader_samples_identical",
];
