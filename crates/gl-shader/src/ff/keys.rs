//! Key types of the fixed-function shader generator (the interfaces of `src/gl/ff/shadergen.ts`). Enumerants
//! are carried as `i64` GL values; absent optional numbers are `None`.

#[derive(Clone, Debug, PartialEq)]
pub struct FFLightKey {
    pub index: i64,
    /// Position w != 0.
    pub positional: bool,
    /// Spot cutoff != 180.
    pub spot: bool,
}

/// GL_COLOR_MATERIAL: face (FRONT, BACK, FRONT_AND_BACK) and mode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FFColorMaterial {
    pub face: i64,
    pub mode: i64,
}

/// Vertex blending of the compatibility profile (EXT_vertex_weighting, ARB_vertex_blend, ARB_matrix_palette).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FFBlend {
    #[default]
    Off,
    /// EXT_vertex_weighting: `w * M0 v + (1 - w) * M1 v` with the weight `w` of the vertex.
    Weighting,
    /// ARB_vertex_blend: the sum of the weighted matrices of the first `n` units (matrix i: `_ff_bm{i}`).
    Units(u8),
    /// ARB_matrix_palette: `units` weighted palette matrices chosen by the matrix indices out of `palette` matrices.
    Palette { units: u8, palette: u8 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct FFVertexKey {
    pub lighting: bool,
    pub lights: Vec<FFLightKey>,
    pub two_side: bool,
    pub local_viewer: bool,
    pub separate_specular: bool,
    /// `None` when GL_COLOR_MATERIAL is disabled.
    pub color_material: Option<FFColorMaterial>,
    pub normalize: bool,
    pub rescale_normal: bool,
    /// Per texture coordinate set: texgen mode of S, T, R, Q (0 = disabled), or `None` when the set is not needed.
    pub tex_coords: Vec<Option<[i64; 4]>>,
    pub fog_coord: bool,
    /// NV_fog_distance: GL_EYE_RADIAL_NV (0x855b) or GL_EYE_PLANE (0x2502) eye distances.
    pub fog_distance: Option<i64>,
    /// Distance attenuation of point sizes.
    pub point_attenuation: bool,
    /// glMaterial between glBegin and glEnd: per-vertex materials in a storage buffer at this binding.
    pub vertex_materials: Option<i64>,
    /// GL_SGIX_polynomial_ffd: the geometry deformation map (`_ff_ffd_*` uniforms) replaces the vertex and normal.
    pub deform_geom: bool,
    /// GL_SGIX_polynomial_ffd: the texture deformation map (`_ff_tffd_*` uniforms) replaces the texture coordinates.
    pub deform_tex: bool,
    /// Vertex blending (`FFBlend::Off`: the plain modelview transform).
    pub blend: FFBlend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FFTarget {
    T1D,
    T2D,
    T3D,
    Cube,
    Rect,
}

impl FFTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            FFTarget::T1D => "1D",
            FFTarget::T2D => "2D",
            FFTarget::T3D => "3D",
            FFTarget::Cube => "CUBE",
            FFTarget::Rect => "RECT",
        }
    }
    pub fn parse(s: &str) -> Option<FFTarget> {
        Some(match s {
            "1D" => FFTarget::T1D,
            "2D" => FFTarget::T2D,
            "3D" => FFTarget::T3D,
            "CUBE" => FFTarget::Cube,
            "RECT" => FFTarget::Rect,
            _ => return None,
        })
    }
}

/// `TexFormatClass` of `src/gl/ff/uniforms.ts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TexFormatClass {
    A,
    L,
    LA,
    I,
    Rgb,
    Rgba,
}

impl TexFormatClass {
    pub fn as_str(self) -> &'static str {
        match self {
            TexFormatClass::A => "A",
            TexFormatClass::L => "L",
            TexFormatClass::LA => "LA",
            TexFormatClass::I => "I",
            TexFormatClass::Rgb => "RGB",
            TexFormatClass::Rgba => "RGBA",
        }
    }
    pub fn parse(s: &str) -> Option<TexFormatClass> {
        Some(match s {
            "A" => TexFormatClass::A,
            "L" => TexFormatClass::L,
            "LA" => TexFormatClass::LA,
            "I" => TexFormatClass::I,
            "RGB" => TexFormatClass::Rgb,
            "RGBA" => TexFormatClass::Rgba,
            _ => return None,
        })
    }
}

/// ATI_envmap_bumpmap: this unit's du / dv texels (rotated by the matrix) offset the coordinates of unit `target`.
#[derive(Clone, Debug, PartialEq)]
pub struct FFBump {
    pub target: i64,
    pub matrix: Vec<f64>,
}

/// The `mode` of a GL_COMBINE unit whose combiner (functions, sources, operands, scales) the fragment shader reads
/// from uniforms (see `shadergen::uniform_combine_key`): one shader serves every such combiner state.
pub const FF_COMBINE_UNIFORMS: i64 = -1;

#[derive(Clone, Debug, PartialEq)]
pub struct FFUnitKey {
    pub unit: i64,
    pub target: FFTarget,
    pub shadow: bool,
    pub format: TexFormatClass,
    /// GL_TEXTURE_ENV_MODE, or [`FF_COMBINE_UNIFORMS`].
    pub mode: i64,
    pub combine_rgb: i64,
    pub combine_alpha: i64,
    pub src_rgb: Vec<i64>,
    pub src_alpha: Vec<i64>,
    pub operand_rgb: Vec<i64>,
    pub operand_alpha: Vec<i64>,
    pub rgb_scale: f64,
    pub alpha_scale: f64,
    /// GL_TEXTURE_LOD_BIAS of the texture environment.
    pub lod_bias: f64,
    pub bump: Option<FFBump>,
    /// Point sprite coordinate replacement for this unit (points only).
    pub coord_replace: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FFFragmentKey {
    /// Enabled units with a complete texture, in unit order.
    pub units: Vec<FFUnitKey>,
    /// Texture units sampled only as crossbar sources.
    pub extra_samples: Vec<FFUnitKey>,
    pub color_sum: bool,
    /// 0 (disabled), GL_LINEAR, GL_EXP or GL_EXP2.
    pub fog: i64,
    /// The fog coordinate is the fragment depth: use |gl_FogFragCoord|.
    pub fog_depth: bool,
    /// GL_SUN_global_alpha: the primary color's alpha is replaced by the `_ff_global_alpha` uniform before texturing.
    pub global_alpha: bool,
    /// GL_NV_register_combiners: the combiners replace the texture environments, the color sum and the fog.
    pub combiners: Option<CombinerKey>,
}

/// One input of a register combiner variable: the input token, the mapping token and the component usage token
/// (NV_register_combiners tokens, see `ff/shadergen.rs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CombinerVar {
    pub input: u32,
    pub mapping: u32,
    pub usage: u32,
}

/// The RGB or the alpha portion of a general combiner stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CombinerPortion {
    /// Variables A, B, C, D.
    pub vars: [CombinerVar; 4],
    pub ab: u32,
    pub cd: u32,
    pub sum: u32,
    pub scale: u32,
    pub bias: u32,
    pub ab_dot: bool,
    pub cd_dot: bool,
    pub mux: bool,
}

/// A general combiner stage. `consts` are the stage's own constant colors (bits of the floats) when
/// GL_PER_STAGE_CONSTANTS_NV is enabled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CombinerStage {
    pub rgb: CombinerPortion,
    pub alpha: CombinerPortion,
    pub consts: Option<[[u32; 4]; 2]>,
}

/// The register combiner configuration: the general stages (in order), the final stage's variables A..G and the
/// global constant colors (bits of the floats).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CombinerKey {
    pub stages: Vec<CombinerStage>,
    pub finals: [CombinerVar; 7],
    pub consts: [[u32; 4]; 2],
    /// GL_COLOR_SUM_CLAMP_NV.
    pub clamp: bool,
}
