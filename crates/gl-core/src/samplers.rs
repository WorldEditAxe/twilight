//! Sampler objects (GL 4.6 chapter 8.2): names, binding to texture units (the binding lives in
//! `TextureBindings`), parameters, and the GL -> WebGPU sampler mapping the draw path uses.

use gpu::{AddressMode, CompareFunction, FilterMode, SamplerDesc};

use crate::context::Profile;
use crate::enums::*;
use crate::formats::{FormatInfo, SampleType};
use crate::query::Values;
use crate::textures::{set_sampler_state, sampler_state_value, ParamVariant, TextureParams, MAX_TEXTURE_UNITS};
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// A sampler object (shared between the contexts of a share group). Its GPU sampler is created by the draw path
/// from [`sampler_desc`] (and cached there).
#[derive(Debug)]
pub struct Sampler {
    pub(crate) params: TextureParams,
    pub(crate) label: String,
}

impl Sampler {
    fn new() -> Self {
        Sampler { params: TextureParams::new(0), label: String::new() }
    }

    /// The object label (`glObjectLabel`).
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Sets the object label.
    pub fn set_label(&mut self, label: &str) {
        self.label = label.to_owned();
    }

    /// The sampler state.
    pub fn params(&self) -> &TextureParams {
        &self.params
    }
}

fn address_mode(w: GLenum) -> AddressMode {
    match w {
        GL_REPEAT => AddressMode::Repeat,
        // GL_CLAMP_TO_BORDER and GL_MIRROR_CLAMP_TO_EDGE have no WebGPU equivalent.
        GL_MIRRORED_REPEAT | GL_MIRROR_CLAMP_TO_EDGE => AddressMode::MirrorRepeat,
        _ => AddressMode::ClampToEdge,
    }
}

fn compare_function(f: GLenum) -> CompareFunction {
    match f {
        GL_NEVER => CompareFunction::Never,
        GL_LESS => CompareFunction::Less,
        GL_EQUAL => CompareFunction::Equal,
        GL_LEQUAL => CompareFunction::LessEqual,
        GL_GREATER => CompareFunction::Greater,
        GL_NOTEQUAL => CompareFunction::NotEqual,
        GL_GEQUAL => CompareFunction::GreaterEqual,
        _ => CompareFunction::Always,
    }
}

/// Sampler-state parameter names (the vector commands' `pname`s of `glSamplerParameter*`).
fn is_sampler_pname(pname: GLenum) -> bool {
    matches!(
        pname,
        GL_TEXTURE_MIN_FILTER
            | GL_TEXTURE_MAG_FILTER
            | GL_TEXTURE_WRAP_S
            | GL_TEXTURE_WRAP_T
            | GL_TEXTURE_WRAP_R
            | GL_TEXTURE_MIN_LOD
            | GL_TEXTURE_MAX_LOD
            | GL_TEXTURE_LOD_BIAS
            | GL_TEXTURE_COMPARE_MODE
            | GL_TEXTURE_COMPARE_FUNC
            | GL_TEXTURE_BORDER_COLOR
            | GL_TEXTURE_MAX_ANISOTROPY
            | GL_TEXTURE_REDUCTION_MODE_ARB
            | 0x8A48 // GL_TEXTURE_SRGB_DECODE_EXT
    )
}

/// How many values a `glSamplerParameter*v` command reads for `pname`, or `None` when `pname` is not a sampler
/// parameter: the caller reports `GL_INVALID_ENUM` without touching the client's memory.
pub fn sampler_param_len(pname: GLenum) -> Option<usize> {
    is_sampler_pname(pname).then(|| if pname == GL_TEXTURE_BORDER_COLOR { 4 } else { 1 })
}

/// How many values a `glTexParameter*v` / `glTextureParameter*v` command reads for `pname`, or `None` when `pname`
/// is not a texture parameter (`GL_INVALID_ENUM`, nothing is read).
pub fn texture_param_len(pname: GLenum) -> Option<usize> {
    let other = matches!(
        pname,
        GL_TEXTURE_BASE_LEVEL
            | GL_TEXTURE_MAX_LEVEL
            | GL_TEXTURE_SWIZZLE_R
            | GL_TEXTURE_SWIZZLE_G
            | GL_TEXTURE_SWIZZLE_B
            | GL_TEXTURE_SWIZZLE_A
            | GL_TEXTURE_SWIZZLE_RGBA
            | GL_DEPTH_STENCIL_TEXTURE_MODE
            | GL_TEXTURE_SPARSE_ARB
            | GL_VIRTUAL_PAGE_SIZE_INDEX_ARB
            | 0x884B // GL_DEPTH_TEXTURE_MODE (compatibility)
            | 0x8191 // GL_GENERATE_MIPMAP (compatibility)
            | 0x8066 // GL_TEXTURE_PRIORITY (compatibility)
    );
    if !is_sampler_pname(pname) && !other {
        return None;
    }
    Some(if matches!(pname, GL_TEXTURE_BORDER_COLOR | GL_TEXTURE_SWIZZLE_RGBA) { 4 } else { 1 })
}

/// The WebGPU sampler of GL sampler state (port of `gpuSampler`): `filterable` is whether the sampled texture's
/// format can be filtered (else every filter is nearest), `comparison` whether the shader samples it through a
/// shadow sampler (the compare function is then the texture's, or `always` when comparison is off).
///
/// A min filter without mipmaps samples the base level only: the LOD is clamped to `[0, 0.25]` so that nearest mip
/// selection stays on level 0 while a positive LOD still picks the minification filter.
pub fn sampler_desc_for(p: &TextureParams, filterable: bool, comparison: bool) -> SamplerDesc {
    let (mut min_f, mut mip_f) = match p.min_filter {
        GL_NEAREST => (FilterMode::Nearest, None),
        GL_LINEAR => (FilterMode::Linear, None),
        GL_NEAREST_MIPMAP_NEAREST => (FilterMode::Nearest, Some(FilterMode::Nearest)),
        GL_LINEAR_MIPMAP_NEAREST => (FilterMode::Linear, Some(FilterMode::Nearest)),
        GL_NEAREST_MIPMAP_LINEAR => (FilterMode::Nearest, Some(FilterMode::Linear)),
        _ => (FilterMode::Linear, Some(FilterMode::Linear)),
    };
    let mut mag_f = if p.mag_filter == GL_NEAREST { FilterMode::Nearest } else { FilterMode::Linear };
    if !filterable {
        min_f = FilterMode::Nearest;
        mag_f = FilterMode::Nearest;
        if mip_f.is_some() {
            mip_f = Some(FilterMode::Nearest);
        }
    }
    let mut aniso = p.max_anisotropy.floor().clamp(1.0, 16.0) as u16;
    if min_f != FilterMode::Linear || mag_f != FilterMode::Linear || mip_f != Some(FilterMode::Linear) {
        aniso = 1;
    }
    let lod_min = p.min_lod.max(0.0);
    let lod_max = lod_min.max(p.max_lod.min(32.0));
    let (lod_min, lod_max) = if mip_f.is_none() { (lod_min.min(0.25), 0.25) } else { (lod_min, lod_max) };
    let compare = comparison.then(|| compare_function(if p.compare_mode == GL_COMPARE_REF_TO_TEXTURE { p.compare_func } else { GL_ALWAYS }));
    SamplerDesc {
        address_mode_u: address_mode(p.wrap_s),
        address_mode_v: address_mode(p.wrap_t),
        address_mode_w: address_mode(p.wrap_r),
        mag_filter: mag_f,
        min_filter: min_f,
        mipmap_filter: mip_f.unwrap_or(FilterMode::Nearest),
        lod_min_clamp: lod_min,
        lod_max_clamp: lod_max,
        compare,
        max_anisotropy: aniso,
    }
}

/// The WebGPU sampler for GL sampler state sampling a texture of `format`: filtering follows the format's sample
/// type, and depth formats with `GL_COMPARE_REF_TO_TEXTURE` use a comparison sampler.
pub fn sampler_desc(params: &TextureParams, format: &FormatInfo) -> SamplerDesc {
    let filterable = matches!(format.sample_type, SampleType::Float | SampleType::Depth);
    let comparison = format.depth && params.compare_mode == GL_COMPARE_REF_TO_TEXTURE;
    sampler_desc_for(params, filterable, comparison)
}

impl Context {
    fn sampler_flags(&self) -> (bool, bool) {
        (self.attribs.profile == Profile::Compatibility, self.attribs.profile == Profile::Es)
    }

    /// `glGenSamplers` / `glCreateSamplers`: names with their objects.
    pub fn gen_samplers(&mut self, n: i32) -> GlResult<Vec<u32>> {
        let n = usize::try_from(n).map_err(|_| GlError::invalid_value("glGenSamplers: n < 0"))?;
        let mut t = self.share.lock();
        let names = t.samplers.gen_names(n);
        for &name in &names {
            t.samplers.insert(name, Sampler::new());
        }
        Ok(names)
    }

    /// `glDeleteSamplers`: unbinds the samplers from this context's units.
    pub fn delete_samplers(&mut self, names: &[u32]) -> GlResult<()> {
        let share = self.share_ref();
        let mut deleted = Vec::new();
        {
            let mut t = share.lock();
            for &name in names.iter().filter(|&&n| n != 0) {
                if t.samplers.remove(name).is_some() {
                    deleted.push(name);
                }
            }
        }
        for name in deleted {
            self.textures.unbind_sampler(name);
            self.bindless_sampler_deleted(name);
        }
        Ok(())
    }

    /// `glIsSampler`.
    pub fn is_sampler(&self, name: u32) -> bool {
        self.share.lock().samplers.is_object(name)
    }

    /// `glBindSampler`.
    pub fn bind_sampler(&mut self, unit: u32, sampler: u32) -> GlResult<()> {
        if unit as usize >= MAX_TEXTURE_UNITS {
            return Err(GlError::invalid_value("glBindSampler: invalid unit"));
        }
        if sampler != 0 && !self.is_sampler(sampler) {
            return Err(GlError::invalid_operation("glBindSampler: invalid sampler"));
        }
        self.textures.set_sampler(unit as usize, sampler);
        Ok(())
    }

    /// `glBindSamplers`: invalid entries are skipped with their error recorded.
    pub fn bind_samplers(&mut self, first: u32, count: i32, samplers: Option<&[u32]>) -> GlResult<()> {
        let count = usize::try_from(count).map_err(|_| GlError::invalid_value("glBindSamplers: negative count"))?;
        if first as usize + count > MAX_TEXTURE_UNITS {
            return Err(GlError::invalid_operation("glBindSamplers: first + count exceeds GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS"));
        }
        for i in 0..count {
            let name = samplers.and_then(|s| s.get(i)).copied().unwrap_or(0);
            if name != 0 && !self.is_sampler(name) {
                self.error(GlError::invalid_operation(format!("glBindSamplers: {name} is not a sampler object")));
                continue;
            }
            self.textures.set_sampler(first as usize + i, name);
        }
        Ok(())
    }

    /// `glSamplerParameter*`.
    pub fn sampler_parameter(&mut self, sampler: u32, pname: GLenum, values: &[f64], variant: ParamVariant) -> GlResult<()> {
        let cmd = match variant {
            ParamVariant::I => "glSamplerParameteri",
            ParamVariant::F => "glSamplerParameterf",
            ParamVariant::Iv => "glSamplerParameteriv",
            ParamVariant::Fv => "glSamplerParameterfv",
            ParamVariant::Iiv => "glSamplerParameterIiv",
            ParamVariant::Iuiv => "glSamplerParameterIuiv",
        };
        let flags = self.sampler_flags();
        let locked = self.sampler_bindless_locked(sampler);
        let mut t = self.share.lock();
        let Some(s) = t.samplers.get_mut(sampler) else { return Err(GlError::invalid_operation(format!("{cmd}: invalid sampler"))) };
        if locked {
            return Err(GlError::invalid_operation(format!("{cmd}: a bindless handle references the sampler")));
        }
        set_sampler_state(&mut s.params, pname, values, cmd, variant, flags)
    }

    /// `glGetSamplerParameter*` (`variant`: `Iv`, `Fv`, `Iiv`, `Iuiv`).
    pub fn get_sampler_parameter(&mut self, sampler: u32, pname: GLenum, variant: ParamVariant) -> GlResult<Values> {
        let cmd = match variant {
            ParamVariant::Fv => "glGetSamplerParameterfv",
            ParamVariant::Iiv => "glGetSamplerParameterIiv",
            ParamVariant::Iuiv => "glGetSamplerParameterIuiv",
            _ => "glGetSamplerParameteriv",
        };
        let (_, es) = self.sampler_flags();
        let clamp_border = self.border_query_clamped();
        let t = self.share.lock();
        let Some(s) = t.samplers.get(sampler) else { return Err(GlError::invalid_operation(format!("{cmd}: invalid sampler"))) };
        sampler_state_value(&s.params, pname, variant, es, clamp_border)
            .ok_or_else(|| GlError::invalid_enum(format!("{cmd}: invalid parameter 0x{pname:X}")))
    }

    /// A copy of the sampler state of sampler object `name` (`None`: no such sampler), for the draw path.
    pub fn sampler_params(&self, name: u32) -> Option<TextureParams> {
        self.share.lock().samplers.get(name).map(|s| s.params.clone())
    }
}
