//! Translator: interpolation info and the qualifier checks of declarations. Ports the second half of
//! `src/glsl/translator/globals.ts` (`interpolationOf`, `gs5Feature`, `check*`); the first half is in `globals.rs`.
#![allow(dead_code)]

use std::sync::LazyLock;

use regex::Regex;

use crate::ast::{Interpolation, Qualifiers, StorageQualifier, TypeSpec};
use crate::error::Result;
use crate::types::{contains64, is64_kind, is_handle_type, scalar_kind, type_name, GType, SampledKind, ScalarKind};

use super::base::Translator;
use super::globals::{InterpolationInfo, QualWhere};
use super::stage_types::{InterpolationKind, ShaderStage};
use super::symbols::Dir;
use super::util::{array_leaf, image_format, leaf_scalar};

static RE_PRECISION_BOOL: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(bool|bvec[234])$").unwrap());

impl Translator {
    pub(crate) fn interpolation_of(&mut self, q: &Qualifiers, t: &GType) -> Result<InterpolationInfo> {
        let mut interpolation = match q.interpolation {
            Some(Interpolation::Flat) => InterpolationKind::Flat,
            Some(Interpolation::Noperspective) => InterpolationKind::Linear,
            _ => InterpolationKind::Perspective,
        };
        let sk = leaf_scalar(t);
        if sk == Some(ScalarKind::Int) || sk == Some(ScalarKind::Uint) || contains64(t) {
            interpolation = InterpolationKind::Flat;
        }
        let sampling = if interpolation == InterpolationKind::Flat {
            None
        } else if q.sample {
            Some("sample".to_string())
        } else if q.centroid {
            Some("centroid".to_string())
        } else {
            None
        };
        let aux_qual = format!(
            "{}{}",
            q.interpolation.map_or("smooth", |i| i.as_str()),
            if q.centroid {
                " centroid"
            } else if q.sample {
                " sample"
            } else {
                ""
            }
        );
        Ok(InterpolationInfo { interpolation, sampling, aux_qual: if aux_qual != "smooth" { Some(aux_qual) } else { None } })
    }

    /// A GLSL 4.00 / GL_ARB_gpu_shader5 feature (or one of `also_by`, TS default `[]`) used in an older desktop shader: an error
    /// (e.g. in GLSL 1.30 with only GL_MESA_shader_integer_functions, the integer subset of ARB_gpu_shader5).
    pub fn gs5_feature(&mut self, what: &str, line: i64, also_by: &[&str]) -> Result<()> {
        if self.es_version != 0 || self.version >= 400 || !self.glsl_source {
            return Ok(());
        }
        if std::iter::once("GL_ARB_gpu_shader5").chain(also_by.iter().copied()).any(|x| self.extension_enabled(x)) {
            return Ok(());
        }
        self.fail(line, format!("{what} requires GLSL 4.00 or GL_ARB_gpu_shader5"))
    }

    /// Interpolation and auxiliary storage qualifiers (smooth, flat, noperspective, centroid, sample, patch) only
    /// apply to shader inputs and outputs, not to vertex inputs or fragment outputs; centroid and sample exclude each
    /// other; the stream layout only applies to geometry shader outputs (GLSL 4.60 sections 4.3, 4.4.2.3, 4.5).
    /// `storage`: the TS string (a storage qualifier spelling, or `"in"` / `"out"` for interface members), None = undefined.
    pub(crate) fn check_aux_qualifiers(&mut self, q: &Qualifiers, where_: QualWhere, storage: Option<&str>, line: i64) -> Result<()> {
        if q.sample {
            self.gs5_feature("'sample'", line, &[])?;
        }
        if q.precise {
            self.gs5_feature("'precise'", line, &[])?;
        }
        if q.precise {
            self.require_es_extension(&["GL_EXT_gpu_shader5", "GL_OES_gpu_shader5"], "'precise'", line)?;
        }
        let aux: Option<&str> = match q.interpolation {
            Some(i) => Some(i.as_str()),
            None => {
                if q.centroid {
                    Some("centroid")
                } else if q.sample {
                    Some("sample")
                } else if q.patch {
                    Some("patch")
                } else {
                    None
                }
            }
        };
        if q.centroid && q.sample {
            return self.fail(line, "'centroid' and 'sample' cannot be used together");
        }
        let io = matches!(storage, Some("in" | "out" | "varying" | "attribute"));
        if let Some(aux) = aux {
            if matches!(where_, QualWhere::Struct | QualWhere::Local | QualWhere::Param) || !io {
                return self.fail(line, format!("'{aux}' can only qualify shader inputs and outputs"));
            }
            if self.stage == ShaderStage::Fragment && storage == Some("out") && self.es_version == 0 {
                return self.fail(line, format!("'{aux}' cannot qualify fragment shader outputs"));
            }
            if self.stage == ShaderStage::Vertex && matches!(storage, Some("in" | "attribute")) && self.es_version == 0 {
                return self.fail(line, format!("'{aux}' cannot qualify vertex shader inputs"));
            }
        }
        if q.layout.iter().any(|l| l.name == "stream") && !(self.stage == ShaderStage::Geometry && storage == Some("out")) {
            return self.fail(line, "layout(stream) only applies to geometry shader outputs");
        }
        Ok(())
    }

    /// Desktop uniform blocks need GLSL 1.40 or ARB_uniform_buffer_object; buffer blocks GLSL 4.30 or ARB_shader_storage_buffer_object.
    /// `storage` is `Uniform` or `Buffer`.
    pub(crate) fn check_block_availability(&mut self, storage: StorageQualifier, line: i64) -> Result<()> {
        if self.es_version != 0 {
            return Ok(());
        }
        if storage == StorageQualifier::Uniform && self.version < 140 && !self.extension_enabled("GL_ARB_uniform_buffer_object") {
            return self.fail(line, "uniform blocks require GLSL 1.40 or GL_ARB_uniform_buffer_object");
        }
        if storage == StorageQualifier::Buffer && self.version < 430 && !self.extension_enabled("GL_ARB_shader_storage_buffer_object") {
            return self.fail(line, "buffer blocks require GLSL 4.30 or GL_ARB_shader_storage_buffer_object");
        }
        Ok(())
    }

    /// ESSL 3.10: buffer, cube map array and multisample array samplers / images need their extensions (core in 3.20).
    pub(crate) fn check_es_opaque_type(&mut self, t: &GType, line: i64) -> Result<()> {
        if self.es_version == 0 {
            return Ok(());
        }
        let leaf = array_leaf(t);
        let (dim, arrayed, ms) = match &leaf {
            GType::Sampler(s) => (s.dim, s.arrayed, s.ms),
            GType::Image(i) => (i.dim, i.arrayed, i.ms),
            _ => return Ok(()),
        };
        if dim == crate::types::SamplerDim::Buffer {
            self.require_es_extension(&["GL_EXT_texture_buffer", "GL_OES_texture_buffer"], &format!("'{}'", type_name(&leaf)), line)?;
        } else if dim == crate::types::SamplerDim::Cube && arrayed {
            self.require_es_extension(
                &["GL_EXT_texture_cube_map_array", "GL_OES_texture_cube_map_array"],
                &format!("'{}'", type_name(&leaf)),
                line,
            )?;
        } else if ms && arrayed {
            self.require_es_extension(&["GL_OES_texture_storage_multisample_2d_array"], &format!("'{}'", type_name(&leaf)), line)?;
        }
        Ok(())
    }

    /// ESSL: fragment shaders have no default float precision: float declarations need one (ESSL 3.00 section 4.5.4).
    pub(crate) fn check_es_float_precision(&mut self, precision: Option<&str>, t: &GType, line: i64) -> Result<()> {
        if self.es_version == 0 || self.stage != ShaderStage::Fragment {
            return Ok(());
        }
        let leaf = array_leaf(t);
        if !matches!(leaf, GType::Scalar(_) | GType::Vector(..) | GType::Matrix(_)) || scalar_kind(&leaf) != Some(ScalarKind::Float) {
            return Ok(());
        }
        if self.precision_of(precision, &leaf).is_none() {
            return self.fail(line, format!("no precision specified for '{}' (fragment shaders have no default float precision)", type_name(t)));
        }
        Ok(())
    }

    /// Storage qualifiers by version (inout only on parameters; in/out globals since GLSL 1.30; interpolation
    /// qualifiers not with varying) and precision qualifiers only on float, int and opaque types (GLSL 4.60 4.7.2).
    pub(crate) fn check_storage_and_precision(&mut self, q: &Qualifiers, spec: &TypeSpec, line: i64, global: bool) -> Result<()> {
        if global && q.storage == Some(StorageQualifier::Inout) {
            return self.fail(line, "'inout' can only qualify function parameters");
        }
        if q.const_in {
            return self.fail(line, "'const in' can only qualify function parameters");
        }
        let block_layout = q.layout.iter().find(|l| ["std140", "std430", "packed", "shared", "row_major", "column_major"].contains(&l.name.as_str()));
        if let Some(bl) = block_layout {
            if global && q.storage != Some(StorageQualifier::Uniform) && q.storage != Some(StorageQualifier::Buffer) {
                return self.fail(line, format!("layout({}) can only qualify uniform or buffer blocks", bl.name));
            }
        }
        let gs4 = self.gpu_shader4();
        let io_ext = ["GL_ARB_explicit_attrib_location", "GL_ARB_separate_shader_objects", "GL_ARB_fragment_coord_conventions"]
            .iter()
            .any(|e| self.extension_enabled(e))
            // EXT_gpu_shader4: `varying out` fragment outputs (parsed as out).
            || (gs4 && self.stage == ShaderStage::Fragment && q.storage == Some(StorageQualifier::Out))
            // ARB_geometry_shader4: `varying in` / `varying out` (and in / out) of geometry shaders.
            || self.geometry_shader4();
        if self.es_version == 0
            && global
            && self.version < 130
            && !io_ext
            && (q.storage == Some(StorageQualifier::In) || q.storage == Some(StorageQualifier::Out))
        {
            return self.fail(line, format!("'{}' global variables require GLSL 1.30", q.storage.map_or("", |s| s.as_str())));
        }
        // EXT_gpu_shader4: flat / noperspective / centroid varyings.
        if self.es_version == 0 && q.storage == Some(StorageQualifier::Varying) && !gs4 {
            if let Some(i) = q.interpolation {
                return self.fail(line, format!("'{}' cannot qualify a varying", i.as_str()));
            }
        }
        if self.es_version == 0 && q.centroid && self.version < 120 && !gs4 {
            return self.fail(line, "'centroid' requires GLSL 1.20");
        }
        let precision = q.precision.as_deref().or(spec.precision.as_deref());
        if precision.is_some_and(|p| !p.is_empty()) {
            if spec.struct_def.is_some() {
                return self.fail(line, "precision qualifiers cannot qualify structures");
            }
            if RE_PRECISION_BOOL.is_match(&spec.name) {
                return self.fail(line, format!("precision qualifiers cannot qualify '{}'", spec.name));
            }
        }
        Ok(())
    }

    /// Memory qualifiers are only allowed on images and buffer variables / blocks; format layout qualifiers only
    /// on image uniforms, matching the image's data type, at most one (GLSL 4.60 sections 4.4.6.2 and 4.10).
    pub(crate) fn check_memory_qualifiers(&mut self, q: &Qualifiers, t: &GType, where_: QualWhere, line: i64) -> Result<()> {
        let leaf = if matches!(t, GType::Array(..)) { array_leaf(t) } else { t.clone() };
        if !q.memory.is_empty() && where_ != QualWhere::Buffer && !matches!(leaf, GType::Image(_)) {
            return self.fail(
                line,
                format!("memory qualifier '{}' is only allowed on images and buffer variables", q.memory.iter().next().cloned().unwrap_or_default()),
            );
        }
        let formats: Vec<&crate::ast::LayoutQualifier> = q.layout.iter().filter(|l| image_format(&l.name).is_some()).collect();
        if formats.is_empty() {
            return Ok(());
        }
        let GType::Image(im) = &leaf else {
            return self.fail(line, format!("format layout qualifier '{}' is only allowed on image variables", formats[0].name));
        };
        if where_ != QualWhere::Global {
            return self.fail(line, format!("format layout qualifier '{}' is only allowed on image variables", formats[0].name));
        }
        if formats.len() > 1 {
            return self.fail(line, "only one format layout qualifier may be specified for an image");
        }
        let f = formats[0].name.as_str();
        let b = f.as_bytes();
        let kind = if f.ends_with("ui") {
            SampledKind::Uint
        } else if f.ends_with('i') && b.len() >= 2 && b[b.len() - 2].is_ascii_digit() {
            SampledKind::Int
        } else {
            SampledKind::Float
        };
        if kind != im.s {
            return self.fail(line, format!("format layout qualifier '{f}' does not match the image type '{}'", type_name(&leaf)));
        }
        Ok(())
    }

    /// layout(component = N) (GLSL 4.60 section 4.4.1.1): needs a location, applies to scalars / vectors (or arrays of
    /// them), doubles start at component 0 or 2, and the components must fit the location (dvec3 / dvec4 cannot).
    pub(crate) fn check_component(&mut self, q: &Qualifiers, t: &GType, has_location: bool, line: i64) -> Result<()> {
        let Some(comp) = self.layout_value(q, "component")?.value() else { return Ok(()) };
        if !has_location {
            return self.fail(line, "layout(component) requires a location");
        }
        let leaf = if matches!(t, GType::Array(..)) { array_leaf(t) } else { t.clone() };
        let (s, n) = match &leaf {
            GType::Scalar(s) => (*s, 1i64),
            GType::Vector(s, n) => (*s, *n as i64),
            _ => return self.fail(line, "layout(component) only applies to scalars and vectors (and arrays of them)"),
        };
        let dbl = is64_kind(Some(s));
        if dbl && (comp % 2 != 0 || n > 2) {
            return self.fail(line, "double layout(component) must be 0 or 2 and the type at most a dvec2");
        }
        if comp + n * if dbl { 2 } else { 1 } > 4 {
            return self.fail(line, format!("layout(component = {comp}) overflows the location"));
        }
        Ok(())
    }

    /// Fragment shader inputs that are or contain integral or double types must be qualified flat (GLSL 4.60
    /// section 4.3.4); in ESSL 3.x, vertex shader outputs that are or contain integers too (ESSL 3.00 section 4.3.6).
    pub(crate) fn check_flat(&mut self, dir: Dir, interpolation: Option<Interpolation>, t: &GType, name: &str, line: i64) -> Result<()> {
        if interpolation == Some(Interpolation::Flat) {
            return Ok(());
        }
        let frag_in = self.stage == ShaderStage::Fragment && dir == Dir::In;
        // (ESSL 3.00 only: from ESSL 3.10 on vertex outputs may feed tessellation / geometry stages, and only fragment
        // inputs need flat; KHR-GLES31 tessellation_shader data_pass_through.)
        let es_vs_out = self.es_version == 300 && self.stage == ShaderStage::Vertex && dir == Dir::Out;
        if !frag_in && !es_vs_out {
            return Ok(());
        }
        fn contains(x: &GType, kinds: &[ScalarKind]) -> bool {
            match x {
                GType::Array(of, _) => contains(of, kinds),
                GType::Struct(s) => s.fields.iter().any(|f| contains(&f.ty, kinds)),
                _ => {
                    let k = if is_handle_type(x) { Some(ScalarKind::Uint) } else { scalar_kind(x) };
                    k.is_some_and(|k| kinds.contains(&k))
                }
            }
        }
        if contains(t, &[ScalarKind::Int, ScalarKind::Uint, ScalarKind::Int64, ScalarKind::Uint64]) {
            return self.fail(
                line,
                format!(
                    "'{name}': {} that are or contain integers must be qualified 'flat'",
                    if frag_in { "fragment shader inputs" } else { "vertex shader outputs" }
                ),
            );
        }
        if frag_in && contains(t, &[ScalarKind::Double]) {
            return self.fail(line, format!("fragment shader input '{name}' of double type must be qualified 'flat'"));
        }
        Ok(())
    }
}
