//! `glGetString` / `glGetStringi`, matching the TypeScript engine (`src/gl/state/strings.ts`, `src/gl/es.ts`).
//!
//! Three flavours as in the TS: desktop (core / compatibility), native OpenGL ES (`nativeES`: ES strings and the
//! `ES_EXTENSIONS` list) and WebGL-style ES (`profile: 'es'` without `api: 'gles'`), which answers like a core
//! context (the WebGL implementation on top supplies its own strings) with the ES exclusions of the extension list.

use std::ffi::{CStr, CString};

use gpu::{Feature, Features};

use crate::context::{ContextAttribs, Profile};
use crate::enums::*;
use crate::strings_lists::{COMPAT, COMPAT_MORE, DESKTOP, DESKTOP_MORE, ES, ES_MORE};
use crate::types::{GLenum, GLuint};
use crate::{Context, GlError, GlResult, VERSION};

/// Extensions only compatibility contexts add after the lists above (the last compatibility block of the TS
/// `extensions()`; a repeat of an earlier name is dropped).
const COMPAT_LATE: [&str; 9] = [
    "GL_ARB_window_pos",
    "GL_EXT_stencil_wrap",
    "GL_EXT_blend_minmax",
    "GL_EXT_blend_subtract",
    "GL_EXT_blend_color",
    "GL_ARB_texture_mirrored_repeat",
    "GL_SGIS_generate_mipmap",
    "GL_SGIS_texture_edge_clamp",
    "GL_ARB_texture_border_clamp",
];

/// `SUBGROUP_SIZE_KHR` of the device (TS `subgroupSize()`): the adapter's `subgroupMaxSize` (`max`, 0 = not
/// reported: 32 assumed, the TS default) when WGSL subgroups have at most 128 invocations (the GL maximum), 1
/// without the feature (every invocation a subgroup of its own: `TranslateFeatures::no_subgroups`).
fn subgroup_size(features: Features, max: u32) -> u32 {
    // (Without subgroups: every invocation is a subgroup of its own, as the KHR_shader_subgroup specification allows.)
    if !features.has(Feature::Subgroups) {
        return 1;
    }
    let n = if max == 0 { 32 } else { max };
    if n <= 128 { n } else { 0 }
}

/// `GL_SUBGROUP_SIZE_KHR` of an adapter (see [`subgroup_size`]).
pub(crate) fn adapter_subgroup_size(adapter: &dyn gpu::GraphicsAdapter) -> u32 {
    subgroup_size(adapter.features(), adapter.info().subgroup_max_size)
}

impl Context {
    /// TS `subgroupSize()`: `GL_SUBGROUP_SIZE_KHR`, 0 when unsupported.
    pub(crate) fn subgroup_size(&self) -> u32 {
        adapter_subgroup_size(&*self.adapter)
    }

    /// TS `subgroupBallot()`: GL_ARB_shader_ballot (subgroups of at most 64 invocations: ballotARB returns 64 bits).
    pub(crate) fn subgroup_ballot(&self) -> bool {
        // (Without subgroups, every invocation is a subgroup of its own.)
        self.subgroup_size() <= 64
    }
}

/// The extensions the conformance level `fast` does not advertise (and `unsafe`, which includes it): the ones whose emulation
/// builds extra passes, rewrites draws or keeps per-draw state (sparse resources, shading rates, mesh shaders, bindless handles,
/// fragment ordering, conservative and programmable-sample rasterization, advanced blending, 64-bit shader integers).
/// Entry points stay callable; nothing reports the support.
pub const FAST_DROPPED_EXTENSIONS: &[&str] = &[
    "GL_ARB_sparse_texture",
    "GL_ARB_sparse_texture2",
    "GL_ARB_sparse_texture_clamp",
    "GL_ARB_sparse_buffer",
    "GL_AMD_sparse_texture",
    "GL_EXT_fragment_shading_rate",
    "GL_EXT_fragment_shading_rate_primitive",
    "GL_EXT_fragment_shading_rate_attachment",
    "GL_EXT_mesh_shader",
    "GL_ARB_bindless_texture",
    "GL_NV_bindless_texture",
    "GL_ARB_fragment_shader_interlock",
    "GL_NV_fragment_shader_interlock",
    "GL_INTEL_fragment_shader_ordering",
    "GL_INTEL_conservative_rasterization",
    "GL_NV_conservative_raster",
    "GL_NV_conservative_raster_dilate",
    "GL_NV_conservative_raster_pre_snap",
    "GL_NV_conservative_raster_pre_snap_triangles",
    "GL_ARB_post_depth_coverage",
    "GL_NV_viewport_swizzle",
    "GL_ARB_sample_locations",
    "GL_NV_sample_locations",
    "GL_AMD_framebuffer_sample_positions",
    "GL_AMD_sample_positions",
    "GL_EXT_window_rectangles",
    "GL_KHR_blend_equation_advanced",
    "GL_KHR_blend_equation_advanced_coherent",
    "GL_NV_framebuffer_multisample_coverage",
    "GL_ARB_gpu_shader_int64",
    "GL_AMD_gpu_shader_int64",
    "GL_NV_shader_atomic_int64",
    "GL_NV_shader_atomic_float",
    "GL_INTEL_shader_atomic_float_minmax",
];

/// The extensions a context advertises, in the TS order and without repeats: the native ES list, or the desktop
/// list with its profile and device dependent additions (WebGL-style ES contexts take the desktop path), less the
/// ones the conformance level leaves out.
fn extension_list(attribs: &ContextAttribs, features: Features, subgroup_max: u32) -> Vec<&'static str> {
    let mut l = extension_list_full(attribs, features, subgroup_max);
    if gpu::Conformance::get().drops_hard_extensions() {
        l.retain(|e| !FAST_DROPPED_EXTENSIONS.contains(e));
    }
    l
}

fn extension_list_full(attribs: &ContextAttribs, features: Features, subgroup_max: u32) -> Vec<&'static str> {
    let mut l: Vec<&'static str> = Vec::new();
    if attribs.is_native_es() {
        l.extend(ES);
        l.extend(ES_MORE);
        if features.has(Feature::TextureCompressionBc) {
            l.extend(["GL_EXT_texture_compression_s3tc", "GL_EXT_texture_compression_rgtc", "GL_EXT_texture_compression_bptc"]);
            // The S3TC subsets and sRGB variants (the same BC formats).
            l.extend([
                "GL_EXT_texture_compression_dxt1",
                "GL_EXT_texture_compression_s3tc_srgb",
                "GL_ANGLE_texture_compression_dxt3",
                "GL_ANGLE_texture_compression_dxt5",
                "GL_NV_texture_compression_s3tc_update",
            ]);
        }
        if !features.has(Feature::TextureCompressionAstc) {
            l.push("GL_KHR_texture_compression_astc_hdr");
        }
        if features.has(Feature::DualSourceBlending) {
            l.push("GL_EXT_blend_func_extended");
        }
        // (32-bit float textures are filtered by hand, and blended in a composite pass, on a device without the features.)
        l.push("GL_OES_texture_float_linear");
        l.push("GL_EXT_float_blend");
        if subgroup_size(features, subgroup_max) > 0 {
            l.push("GL_KHR_shader_subgroup");
        }
        // EGL images of the embedder's EGL: not last (dEQP-EGL's sharing tests never match the last name).
        if attribs.egl_images {
            let at = l.iter().position(|e| *e == "GL_OES_EGL_sync").map_or(0, |i| i + 1);
            l.insert(at, "GL_OES_EGL_image");
        }
        return dedup(l);
    }
    let (es, compat) = (attribs.profile == Profile::Es, attribs.profile == Profile::Compatibility);
    // (A device without the BC formats has them decoded on upload.)
    let bc = features.has(Feature::TextureCompressionBc) || !es;
    l.extend(DESKTOP);
    // (Mesa lists these in the core profile too; programs look for them although they are core since 2.1.)
    l.extend(["GL_ARB_pixel_buffer_object", "GL_EXT_pixel_buffer_object"]);
    if compat {
        l.extend(COMPAT);
    }
    if bc {
        l.extend(["GL_ARB_texture_compression_bptc", "GL_ARB_texture_compression_rgtc", "GL_EXT_texture_compression_rgtc", "GL_EXT_texture_compression_s3tc"]);
    }
    // Luminance (alpha) RGTC blocks of the compatibility profile; FXT1 (decoded on the CPU).
    // (Decoded on upload, as RGTC, on devices without the BC formats.)
    if compat {
        l.extend(["GL_EXT_texture_compression_latc", "GL_ATI_texture_compression_3dc"]);
    }
    if !es {
        l.push("GL_3DFX_texture_compression_FXT1");
    }
    // ASTC: native, or decoded on upload on devices without the feature; the HDR profile when decoding.
    l.extend(["GL_KHR_texture_compression_astc_ldr", "GL_KHR_texture_compression_astc_sliced_3d"]);
    if !features.has(Feature::TextureCompressionAstc) && !es {
        l.push("GL_KHR_texture_compression_astc_hdr");
    }
    // (On a device without dual-source blending the second output blends in a composite pass.)
    if features.has(Feature::DualSourceBlending) || !es {
        l.push("GL_ARB_blend_func_extended");
    }
    if compat {
        l.push("GL_ARB_imaging");
    }
    l.extend(["GL_KHR_robustness", "GL_KHR_robust_buffer_access_behavior", "GL_KHR_no_error"]);
    if !es {
        l.extend(["GL_ARB_robustness", "GL_ARB_robust_buffer_access_behavior"]);
    }
    l.push("GL_KHR_context_flush_control");
    if !es {
        l.extend([
            "GL_MESA_pack_invert",
            "GL_EXT_debug_label",
            "GL_EXT_depth_bounds_test",
            "GL_INTEL_blackhole_render",
            "GL_EXT_shader_clock",
            "GL_EXT_shader_realtime_clock",
            "GL_AMD_texture_texture4",
            "GL_AMD_seamless_cubemap_per_texture",
            "GL_EXT_texture_sRGB_decode",
            "GL_EXT_texture_sRGB_R8",
            "GL_EXT_texture_sRGB_RG8",
        ]);
        // (Without depth-clip-control: the depth clamp emulation, clipping the plane that is not clamped by hand.)
        l.push("GL_AMD_depth_clamp_separate");
    }
    if !es {
        l.extend(DESKTOP_MORE);
    }
    if compat {
        l.extend(COMPAT_MORE);
    }
    if compat {
        l.extend(["GL_NV_fog_distance", "GL_NV_copy_depth_to_color", "GL_NV_half_float", "GL_NV_texture_env_combine4", "GL_ATI_envmap_bumpmap"]);
    }
    if !es {
        l.extend([
            "GL_AMD_pinned_memory",
            "GL_NV_alpha_to_coverage_dither_control",
            "GL_APPLE_object_purgeable",
            "GL_EXT_window_rectangles",
            "GL_EXT_shader_image_load_store",
            "GL_AMD_performance_monitor",
            "GL_INTEL_performance_query",
            "GL_AMD_framebuffer_multisample_advanced",
            "GL_EXT_memory_object",
            "GL_EXT_memory_object_fd",
            "GL_EXT_semaphore",
            "GL_EXT_semaphore_fd",
        ]);
    }
    // GLSL extensions of the device (`deviceGlslExtensions` without the KHR subgroup ones), then GL_KHR_shader_subgroup.
    let sg = subgroup_size(features, subgroup_max);
    if sg <= 64 {
        l.push("GL_ARB_shader_ballot");
    }
    l.push("GL_AMD_gpu_shader_half_float");
    if sg > 0 {
        l.push("GL_NV_shader_subgroup_partitioned");
        l.push("GL_KHR_shader_subgroup");
    }
    if compat {
        l.extend(COMPAT_LATE);
    }
    dedup(l)
}

fn dedup(l: Vec<&'static str>) -> Vec<&'static str> {
    let mut seen = std::collections::HashSet::new();
    l.into_iter().filter(|e| seen.insert(*e)).collect()
}

/// The `GL_SHADING_LANGUAGE_VERSION` list of `glGetStringi` (desktop and WebGL-style contexts).
fn glsl_versions(attribs: &ContextAttribs) -> Vec<String> {
    let core = ["460", "450", "440", "430", "420", "410", "400", "330"];
    let mut v = Vec::new();
    if attribs.profile == Profile::Compatibility {
        for c in core {
            v.push(format!("{c} core"));
            v.push(format!("{c} compatibility"));
        }
        v.extend(["150 core", "150 compatibility", "140", "130", "120", "110"].map(String::from));
    } else {
        v.extend(core.map(|c| format!("{c} core")));
        v.extend(["150 core", "140"].map(String::from));
    }
    v.extend(["320 es", "310 es", "300 es", "100"].map(String::from));
    v
}

fn cstring(s: &str) -> CString {
    CString::new(s).expect("string without NUL")
}

/// The strings of a context, kept so that references to them live as long as the context.
#[derive(Debug)]
pub(crate) struct Strings {
    vendor: CString,
    renderer: CString,
    version: CString,
    glsl: CString,
    /// All extensions, space separated; `None` in the core profile and WebGL-style ES (glGetStringi only).
    extensions: Option<CString>,
    extension_list: Vec<CString>,
    glsl_list: Vec<CString>,
    spirv_list: Vec<CString>,
    native_es: bool,
}

/// The version after `Mesa ` in a renderer string such as `Twilight [1.0.0-beta] <-> radv: Mesa 26.0.8-1` (digits and dots only).
fn mesa_version(renderer: &str) -> Option<String> {
    let rest = renderer.split("Mesa ").nth(1)?;
    let v: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
    (v.chars().next().is_some_and(|c| c.is_ascii_digit()) && v.contains('.')).then_some(v.trim_end_matches('.').to_owned())
}

impl Strings {
    pub fn new(a: &ContextAttribs, features: Features, subgroup_max: u32, renderer: &str) -> Self {
        let esv = a.es_version();
        let (version, glsl) = if a.is_native_es() {
            (
                format!("OpenGL ES {}.{} Twilight {VERSION}", esv / 100, esv / 10 % 10),
                // No vendor text after the number (as Mesa): Piglit reads the last word of the line as the version.
                if esv < 300 { "OpenGL ES GLSL ES 1.00".to_owned() } else { format!("OpenGL ES GLSL ES {}.{}0", esv / 100, esv / 10 % 10) },
            )
        } else {
            // A 3.1 request with GL_ARB_compatibility is an OpenGL 3.1 context (3.1 has no profiles).
            let gl31 = a.profile == Profile::Compatibility && a.major == 3 && a.minor == 1;
            let profile = if a.profile == Profile::Compatibility { "Compatibility" } else { "Core" };
            // When the host driver is Mesa (the renderer says so), the version names it the way Mesa's own drivers do
            // (`... Mesa 26.0.8`): programs that match "Mesa" in the renderer take the driver version from here (Super Tux Kart's
            // graphical restrictions read Twilight's own version as Mesa's and switch off buffer storage, S3TC and geometry shaders).
            let host = mesa_version(renderer).map_or(String::new(), |v| format!("Mesa {v} (Twilight {VERSION})"));
            let tail = if host.is_empty() { format!("Twilight {VERSION}") } else { host };
            (if gl31 { format!("3.1.0 {tail}") } else { format!("4.6.0 {profile} Profile {tail}") }, "4.60 Twilight".to_owned())
        };
        let list = extension_list(a, features, subgroup_max);
        Strings {
            vendor: cstring("Twilight"),
            renderer: cstring(renderer),
            version: cstring(&version),
            glsl: cstring(&glsl),
            extensions: (a.is_native_es() || a.profile == Profile::Compatibility).then(|| cstring(&list.join(" "))),
            extension_list: list.into_iter().map(cstring).collect(),
            glsl_list: glsl_versions(a).iter().map(|s| cstring(s)).collect(),
            spirv_list: gl_shader::spirv::SPIRV_EXTENSIONS.iter().map(|s| cstring(s)).collect(),
            native_es: a.is_native_es(),
        }
    }

    pub fn extension_count(&self) -> usize {
        self.extension_list.len()
    }

    /// `GL_NUM_SHADING_LANGUAGE_VERSIONS`.
    pub fn glsl_version_count(&self) -> usize {
        self.glsl_list.len()
    }

    /// `GL_NUM_SPIR_V_EXTENSIONS`.
    pub fn spirv_extension_count(&self) -> usize {
        self.spirv_list.len()
    }
}

impl Context {
    /// `glGetString`. The reference lives as long as the context.
    pub fn get_string(&mut self, name: GLenum) -> GlResult<&CStr> {
        let s = &self.strings;
        match name {
            GL_VENDOR => Ok(&s.vendor),
            GL_RENDERER => Ok(&s.renderer),
            GL_VERSION => Ok(&s.version),
            GL_SHADING_LANGUAGE_VERSION => Ok(&s.glsl),
            // The extension string was removed from the core profile (glGetStringi there).
            GL_EXTENSIONS if s.extensions.is_some() => Ok(s.extensions.as_deref().unwrap_or(&s.vendor)),
            GL_PROGRAM_ERROR_STRING_ARB if self.is_compat() => Ok(self.compat.arb.error_string.as_c_str()),
            _ => Err(GlError::invalid_enum("glGetString: invalid name")),
        }
    }

    /// `glGetStringi`.
    pub fn get_string_i(&mut self, name: GLenum, index: GLuint) -> GlResult<&CStr> {
        let s = &self.strings;
        let list = match name {
            GL_EXTENSIONS => &s.extension_list,
            GL_SHADING_LANGUAGE_VERSION if !s.native_es => &s.glsl_list,
            GL_SPIR_V_EXTENSIONS => &s.spirv_list,
            _ => return Err(GlError::invalid_enum("glGetStringi: invalid name")),
        };
        list.get(index as usize).map(CString::as_c_str).ok_or_else(|| GlError::invalid_value("glGetStringi: index out of range"))
    }
}

#[cfg(test)]
mod tests {
    use super::mesa_version;
    use crate::context::{test_context, test_context_with, Profile};
    use crate::enums::*;

    fn s(c: &mut crate::Context, name: u32) -> String {
        c.get_string(name).unwrap().to_str().unwrap().to_owned()
    }

    fn all(c: &mut crate::Context) -> Vec<String> {
        (0..).map_while(|i| c.get_string_i(GL_EXTENSIONS, i).ok().map(|s| s.to_str().unwrap().to_owned())).collect()
    }

    fn native_es(major: u32, minor: u32) -> (crate::Context, std::sync::Arc<gpu::testing::NullAdapter>) {
        test_context_with(|a| {
            a.profile = Profile::Es;
            a.api_gles = true;
            a.major = major;
            a.minor = minor;
        })
    }

    #[test]
    fn es_versions_per_flavour() {
        use crate::ContextAttribs;
        let mk = |profile, api_gles, major, minor| ContextAttribs { profile, api_gles, major, minor, ..ContextAttribs::default() };
        assert_eq!(mk(Profile::Core, false, 4, 6).es_version(), 0);
        assert_eq!(mk(Profile::Compatibility, false, 3, 1).es_version(), 0);
        assert_eq!(mk(Profile::Es, false, 3, 2).es_version(), 300, "WebGL-style");
        assert_eq!(mk(Profile::Es, true, 2, 0).es_version(), 200);
        assert_eq!(mk(Profile::Es, true, 3, 1).es_version(), 310);
        assert_eq!(mk(Profile::Es, true, 3, 15).es_version(), 390, "the minor is capped at 9");
        assert_eq!(mk(Profile::Es, true, 4, 6).es_version(), 320, "an unknown major takes the default");
        assert!(mk(Profile::Es, true, 3, 2).is_native_es() && !mk(Profile::Es, false, 3, 2).is_native_es());
    }

    #[test]
    fn vertex_array_defaults_follow_the_flavour() {
        let (core, _) = test_context();
        assert!(!core.client_arrays_enabled() && !core.default_vertex_array());
        let (compat, _) = test_context_with(|a| a.profile = Profile::Compatibility);
        assert!(compat.client_arrays_enabled() && compat.default_vertex_array());
        let (webgl, _) = test_context_with(|a| a.profile = Profile::Es);
        assert!(!webgl.client_arrays_enabled() && !webgl.default_vertex_array());
        let (es, _) = native_es(3, 2);
        assert!(es.client_arrays_enabled() && es.default_vertex_array());
        let (off, _) = test_context_with(|a| {
            a.profile = Profile::Es;
            a.api_gles = true;
            a.client_arrays = Some(false);
        });
        assert!(!off.client_arrays_enabled() && off.default_vertex_array());
    }

    #[test]
    fn core_strings() {
        let (mut c, _) = test_context();
        assert_eq!(s(&mut c, GL_VENDOR), "Twilight");
        assert_eq!(s(&mut c, GL_RENDERER), "Twilight [1.0.0-beta] <-> WebGPU");
        assert_eq!(s(&mut c, GL_VERSION), "4.6.0 Core Profile Twilight 1.0.0-beta");
        assert_eq!(s(&mut c, GL_SHADING_LANGUAGE_VERSION), "4.60 Twilight");
        assert_eq!(c.get_string(GL_EXTENSIONS).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.get_string(0).unwrap_err().code, GL_INVALID_ENUM);
    }

    #[test]
    fn compat_native_es_and_webgl_strings() {
        let (mut c, _) = test_context_with(|a| a.profile = Profile::Compatibility);
        assert_eq!(s(&mut c, GL_VERSION), "4.6.0 Compatibility Profile Twilight 1.0.0-beta");
        assert!(s(&mut c, GL_EXTENSIONS).starts_with("GL_ARB_ES2_compatibility"));
        assert!(s(&mut c, GL_EXTENSIONS).split(' ').any(|e| e == "GL_ARB_compatibility"));
        let (mut c31, _) = test_context_with(|a| {
            a.profile = Profile::Compatibility;
            a.major = 3;
            a.minor = 1;
        });
        assert_eq!(s(&mut c31, GL_VERSION), "3.1.0 Twilight 1.0.0-beta");
        let (mut e, _) = native_es(3, 2);
        assert_eq!(s(&mut e, GL_VERSION), "OpenGL ES 3.2 Twilight 1.0.0-beta");
        assert_eq!(s(&mut e, GL_SHADING_LANGUAGE_VERSION), "OpenGL ES GLSL ES 3.20");
        assert!(s(&mut e, GL_EXTENSIONS).contains("GL_OES_compressed_ETC1_RGB8_texture"));
        let (mut e31, _) = native_es(3, 1);
        assert_eq!(s(&mut e31, GL_VERSION), "OpenGL ES 3.1 Twilight 1.0.0-beta");
        assert_eq!(s(&mut e31, GL_SHADING_LANGUAGE_VERSION), "OpenGL ES GLSL ES 3.10");
        let (mut e2, _) = native_es(2, 0);
        assert_eq!(s(&mut e2, GL_VERSION), "OpenGL ES 2.0 Twilight 1.0.0-beta");
        assert_eq!(s(&mut e2, GL_SHADING_LANGUAGE_VERSION), "OpenGL ES GLSL ES 1.00");
        assert_eq!(e2.get_string_i(GL_SHADING_LANGUAGE_VERSION, 0).unwrap_err().code, GL_INVALID_ENUM);
        // A WebGL-style context answers like a core one.
        let (mut w, _) = test_context_with(|a| a.profile = Profile::Es);
        assert_eq!(s(&mut w, GL_VERSION), "4.6.0 Core Profile Twilight 1.0.0-beta");
        assert_eq!(w.get_string(GL_EXTENSIONS).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(w.get_string_i(GL_SHADING_LANGUAGE_VERSION, 0).unwrap().to_str().unwrap(), "460 core");
    }

    #[test]
    fn indexed_strings() {
        let (mut c, _) = test_context();
        assert_eq!(c.get_string_i(GL_EXTENSIONS, 0).unwrap().to_str().unwrap(), "GL_ARB_ES2_compatibility");
        assert_eq!(c.get_string_i(GL_EXTENSIONS, 1000).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.get_string_i(GL_SHADING_LANGUAGE_VERSION, 0).unwrap().to_str().unwrap(), "460 core");
        assert_eq!(c.get_string_i(GL_SHADING_LANGUAGE_VERSION, 7).unwrap().to_str().unwrap(), "330 core");
        assert_eq!(c.get_string_i(GL_SHADING_LANGUAGE_VERSION, 9).unwrap().to_str().unwrap(), "140");
        assert_eq!(c.get_string_i(GL_SHADING_LANGUAGE_VERSION, 13).unwrap().to_str().unwrap(), "100");
        assert_eq!(c.get_string_i(GL_SHADING_LANGUAGE_VERSION, 14).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(c.get_string_i(GL_VENDOR, 0).unwrap_err().code, GL_INVALID_ENUM);
        assert_eq!(c.get_string_i(GL_SPIR_V_EXTENSIONS, 0).unwrap().to_str().unwrap(), "SPV_KHR_storage_buffer_storage_class");
        let (mut k, _) = test_context_with(|a| a.profile = Profile::Compatibility);
        assert_eq!(k.get_string_i(GL_EXTENSIONS, 1000).unwrap_err().code, GL_INVALID_VALUE);
        assert_eq!(k.get_string_i(GL_SHADING_LANGUAGE_VERSION, 1).unwrap().to_str().unwrap(), "460 compatibility");
        assert_eq!(k.get_string_i(GL_SHADING_LANGUAGE_VERSION, 25).unwrap().to_str().unwrap(), "100");
        assert_eq!(k.get_string_i(GL_SHADING_LANGUAGE_VERSION, 26).unwrap_err().code, GL_INVALID_VALUE);
    }

    fn has(l: &[String], e: &str) -> bool {
        l.iter().any(|x| x == e)
    }

    #[test]
    fn mesa_hosts_are_named_in_the_version() {
        assert_eq!(mesa_version("Twilight [1.0.0-beta] <-> radv: Mesa 26.0.8-1").as_deref(), Some("26.0.8"));
        assert_eq!(mesa_version("Twilight [1.0.0-beta] <-> WebGPU"), None);
        assert_eq!(mesa_version("Twilight [1.0.0-beta] <-> Mesa abc"), None);
    }

    #[test]
    fn extension_lists_per_flavour() {
        let (mut core, _) = test_context();
        let l = all(&mut core);
        for e in ["GL_ARB_direct_state_access", "GL_KHR_debug", "GL_ARB_compute_shader", "GL_ARB_vertex_array_object", "GL_EXT_direct_state_access", "GL_ARB_robustness", "GL_3DFX_texture_compression_FXT1"] {
            assert!(has(&l, e), "{e}");
        }
        for e in ["GL_ARB_compatibility", "GL_ARB_vertex_shader", "GL_EXT_stencil_wrap"] {
            assert!(!has(&l, e), "core has no {e}");
        }
        let unique: std::collections::HashSet<_> = l.iter().collect();
        assert_eq!(unique.len(), l.len(), "no repeats");
        assert_eq!(core.strings.extension_count(), l.len());
        let (mut compat, _) = test_context_with(|a| a.profile = Profile::Compatibility);
        let k = all(&mut compat);
        // reported by the vitest run: compatibility contexts advertise these
        for e in ["GL_ARB_vertex_shader", "GL_EXT_stencil_wrap", "GL_ARB_compatibility", "GL_SGIS_generate_mipmap", "GL_ARB_texture_compression", "GL_ARB_imaging", "GL_ARB_vertex_program"] {
            assert!(has(&k, e), "{e}");
        }
        let unique: std::collections::HashSet<_> = k.iter().collect();
        assert_eq!(unique.len(), k.len(), "no repeats");
        assert_eq!(s(&mut compat, GL_EXTENSIONS).split(' ').count(), k.len());
        // native ES: its own list
        let (mut es, _) = native_es(3, 2);
        let e = all(&mut es);
        for x in ["GL_KHR_debug", "GL_OES_copy_image", "GL_EXT_texture_buffer", "GL_OES_texture_half_float", "GL_OES_compressed_ETC1_RGB8_texture", "GL_EXT_geometry_shader", "GL_OES_EGL_sync", "GL_KHR_texture_compression_astc_hdr"] {
            assert!(has(&e, x), "{x}");
        }
        assert!(!has(&e, "GL_ARB_direct_state_access") && !has(&e, "GL_3DFX_texture_compression_FXT1"));
        assert!(!has(&e, "GL_OES_EGL_image"), "only with the embedder's EGL images");
        assert_eq!(s(&mut es, GL_EXTENSIONS).split(' ').count(), e.len());
        let unique: std::collections::HashSet<_> = e.iter().collect();
        assert_eq!(unique.len(), e.len(), "no repeats");
        // WebGL-style ES: the desktop list without the desktop-only entries
        let (mut w, _) = test_context_with(|a| a.profile = Profile::Es);
        let wl = all(&mut w);
        assert!(has(&wl, "GL_KHR_debug") && has(&wl, "GL_KHR_robustness"));
        for x in ["GL_ARB_robustness", "GL_3DFX_texture_compression_FXT1", "GL_MESA_pack_invert", "GL_KHR_texture_compression_astc_hdr", "GL_AMD_pinned_memory"] {
            assert!(!has(&wl, x), "WebGL-style has no {x}");
        }
    }

    #[test]
    fn extension_lists_follow_the_device() {
        use gpu::Feature::*;
        let list = |attribs: fn(&mut crate::ContextAttribs), features: &[gpu::Feature]| {
            let adapter = std::sync::Arc::new(gpu::testing::NullAdapter::with_features(features.iter().copied().collect()));
            let mut a = crate::ContextAttribs::default();
            attribs(&mut a);
            let mut c = crate::Context::new(adapter, &a, None);
            all(&mut c)
        };
        let none = list(|_| {}, &[]);
        // (Decoded and blended in a composite pass where the device has no feature for them; subgroups of one invocation, the separate depth clamps
        // emulated: every extension of a device with the features is listed without them.)
        assert!(has(&none, "GL_EXT_texture_compression_s3tc") && has(&none, "GL_ARB_blend_func_extended") && has(&none, "GL_KHR_shader_subgroup"));
        assert!(has(&none, "GL_AMD_depth_clamp_separate") && has(&none, "GL_NV_shader_subgroup_partitioned"));
        assert!(has(&none, "GL_KHR_texture_compression_astc_hdr") && has(&none, "GL_AMD_gpu_shader_half_float"));
        let full = list(|_| {}, &[TextureCompressionBc, TextureCompressionAstc, DualSourceBlending, DepthClipControl, Subgroups]);
        for e in ["GL_EXT_texture_compression_s3tc", "GL_ARB_texture_compression_bptc", "GL_ARB_blend_func_extended", "GL_AMD_depth_clamp_separate", "GL_KHR_shader_subgroup", "GL_ARB_shader_ballot"] {
            assert!(has(&full, e), "{e}");
        }
        assert!(!has(&full, "GL_KHR_texture_compression_astc_hdr"), "native ASTC is LDR only");
        let compat = list(|a| a.profile = Profile::Compatibility, &[TextureCompressionBc]);
        assert!(has(&compat, "GL_EXT_texture_compression_latc") && has(&compat, "GL_ATI_texture_compression_3dc"));
        let es = list(
            |a| {
                a.profile = Profile::Es;
                a.api_gles = true;
                a.egl_images = true;
            },
            &[TextureCompressionBc, Float32Filterable, Float32Blendable],
        );
        for e in ["GL_EXT_texture_compression_bptc", "GL_OES_texture_float_linear", "GL_EXT_float_blend"] {
            assert!(has(&es, e), "{e}");
        }
        let at = es.iter().position(|e| e == "GL_OES_EGL_sync").unwrap();
        assert_eq!(es[at + 1], "GL_OES_EGL_image");
        assert_eq!(es.iter().filter(|e| *e == "GL_OES_texture_float_linear").count(), 1);
    }

    #[test]
    fn extension_profiles_of_the_desktop_and_es_additions() {
        let (mut core, _) = test_context();
        let (mut compat, _) = test_context_with(|a| a.profile = Profile::Compatibility);
        let (mut es, _) = native_es(3, 2);
        let (mut webgl, _) = test_context_with(|a| a.profile = Profile::Es);
        let (c, k, e, w) = (all(&mut core), all(&mut compat), all(&mut es), all(&mut webgl));
        // Core, compatibility and native ES (registry supported contains gles2).
        for x in ["GL_NV_sample_locations", "GL_EXT_EGL_image_storage"] {
            assert!(has(&c, x) && has(&k, x) && has(&e, x), "{x}");
        }
        // Core and compatibility only (registry supported="gl|glcore"): not native ES.
        assert!(has(&c, "GL_ARB_sample_locations") && has(&k, "GL_ARB_sample_locations") && !has(&e, "GL_ARB_sample_locations"));
        // Compatibility only (desktop, registry supported="gl"): not in core, not in native ES.
        for x in ["GL_SGIX_async", "GL_ATI_vertex_array_object", "GL_NV_draw_texture", "GL_AMD_sample_positions", "GL_SUN_vertex"] {
            assert!(has(&k, x) && !has(&c, x) && !has(&e, x) && !has(&w, x), "{x}");
        }
        // Compatibility only (registry supported="gl"; the register combiners, fog function and SGIX sprite / polynomial FFD).
        for x in ["GL_NV_register_combiners", "GL_NV_register_combiners2", "GL_SGIS_fog_function", "GL_SGIX_sprite", "GL_SGIX_polynomial_ffd"] {
            assert!(has(&k, x) && !has(&c, x) && !has(&e, x) && !has(&w, x), "{x}");
        }
        // The audited additions (strings-audit.md): compatibility only, then native ES only.
        for x in [
            "GL_AMD_query_buffer_object", "GL_GREMEDY_string_marker", "GL_INGR_blend_func_separate", "GL_OES_read_format",
            "GL_SGIS_point_parameters", "GL_SGIS_texture_lod", "GL_SGIX_depth_texture", "GL_SGIX_flush_raster", "GL_SGI_color_table",
            "GL_SGIS_texture_border_clamp", "GL_HP_image_transform", "GL_IBM_vertex_array_lists", "GL_3DFX_tbuffer",
        ] {
            assert!(has(&k, x) && !has(&c, x) && !has(&e, x) && !has(&w, x), "{x}");
        }
        // Not added (incomplete upstream): EXT_coordinate_frame.
        assert!(!has(&k, "GL_EXT_coordinate_frame") && !has(&c, "GL_EXT_coordinate_frame") && !has(&e, "GL_EXT_coordinate_frame"));
        // EXT_pixel_transform: compatibility only.
        assert!(has(&k, "GL_EXT_pixel_transform") && !has(&c, "GL_EXT_pixel_transform") && !has(&e, "GL_EXT_pixel_transform") && !has(&w, "GL_EXT_pixel_transform"));
        for x in [
            "GL_APPLE_texture_max_level", "GL_APPLE_texture_packed_float", "GL_ANGLE_depth_texture", "GL_MESA_sampler_objects",
            "GL_NV_viewport_array", "GL_EXT_multisampled_render_to_texture2", "GL_NV_texture_border_clamp",
        ] {
            assert!(has(&e, x) && !has(&c, x) && !has(&k, x) && !has(&w, x), "{x}");
        }
        // Compatibility and native ES (supported="gl|gles2"), not core.
        assert!(has(&k, "GL_EXT_framebuffer_blit_layers") && has(&e, "GL_EXT_framebuffer_blit_layers") && !has(&c, "GL_EXT_framebuffer_blit_layers"));
        // Native ES only: never on a desktop context, nor on the WebGL-style one.
        for x in ["GL_QCOM_tiled_rendering", "GL_QCOM_shading_rate", "GL_ANGLE_translated_shader_source", "GL_ARM_shader_core_properties"] {
            assert!(has(&e, x) && !has(&c, x) && !has(&k, x) && !has(&w, x), "{x}");
        }
        // Pixel buffer objects are part of every desktop context (they are core in 2.1; an extension list still names them).
        for x in ["GL_ARB_pixel_buffer_object", "GL_EXT_pixel_buffer_object"] {
            assert!(has(&c, x) && has(&k, x), "{x}");
        }
        // No extension string repeats within a profile's list, and the counts are the GL_NUM_EXTENSIONS values.
        for (name, l, n) in [("core", &c, 248), ("compat", &k, 399), ("native ES", &e, 173)] {
            let unique: std::collections::HashSet<_> = l.iter().collect();
            assert_eq!(unique.len(), l.len(), "{name}: no repeats");
            assert_eq!(l.len(), n, "{name}: GL_NUM_EXTENSIONS");
        }
        assert_eq!(core.strings.extension_count(), c.len());
        assert_eq!(compat.strings.extension_count(), k.len());
        assert_eq!(es.strings.extension_count(), e.len());
        assert_eq!(s(&mut es, GL_EXTENSIONS).split(' ').count(), e.len());
    }

    #[test]
    fn source_lists_have_no_repeats() {
        use super::COMPAT_LATE;
        use crate::strings_lists::{COMPAT, COMPAT_MORE, DESKTOP, DESKTOP_MORE, ES, ES_MORE};
        // The raw concatenation each profile draws from (strings.rs extension_list), before any dedup.
        let raw: [(&str, Vec<&str>); 3] = [
            ("core", DESKTOP.iter().chain(DESKTOP_MORE).copied().collect()),
            ("compat", DESKTOP.iter().chain(COMPAT).chain(DESKTOP_MORE).chain(COMPAT_MORE).chain(COMPAT_LATE.iter()).copied().collect()),
            ("native ES", ES.iter().chain(ES_MORE).copied().collect()),
        ];
        for (name, l) in raw {
            let unique: std::collections::HashSet<_> = l.iter().collect();
            assert_eq!(unique.len(), l.len(), "{name}: a string is listed twice in the source lists");
        }
    }
}
