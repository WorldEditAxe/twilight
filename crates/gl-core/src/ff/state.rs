//! Fixed-function state of the compatibility profile (port of `src/gl/ff/state.ts`; GL 4.6 compatibility,
//! chapters 12-14 and 16): matrix stacks, lighting, materials, texture environments, texture coordinate
//! generation, fog, alpha test, user clip planes and point parameters. Initial values follow the state tables
//! (GL 4.6 compatibility section 23).

use std::collections::BTreeSet;

use super::math::{identity, Mat4};
use crate::enums::*;

pub const FF_MAX_LIGHTS: usize = 8;
pub const FF_MAX_CLIP_PLANES: usize = 8;
/// `GL_MAX_TEXTURE_UNITS` (conventional texture units with texture environments and matrices).
pub const FF_MAX_TEXTURE_UNITS: usize = 8;
/// `GL_MAX_TEXTURE_COORDS`.
pub const FF_MAX_TEXTURE_COORDS: usize = 8;
pub const MAX_MODELVIEW_STACK_DEPTH: usize = 32;
pub const MAX_PROJECTION_STACK_DEPTH: usize = 32;
pub const MAX_TEXTURE_STACK_DEPTH: usize = 10;
pub const MAX_COLOR_MATRIX_STACK_DEPTH: usize = 10;
/// ARB_vertex_program / ARB_fragment_program: `GL_MAX_PROGRAM_MATRICES_ARB`.
pub const MAX_PROGRAM_MATRICES: usize = 8;
/// `GL_MAX_PROGRAM_MATRIX_STACK_DEPTH_ARB`.
pub const MAX_PROGRAM_MATRIX_STACK_DEPTH: usize = 4;

pub type Vec4 = [f64; 4];

/// A matrix stack (the top is the current matrix).
#[derive(Clone, Debug)]
pub struct MatrixStack {
    pub stack: Vec<Mat4>,
    pub max_depth: usize,
}

impl MatrixStack {
    pub fn new(max_depth: usize) -> Self {
        MatrixStack { stack: vec![identity()], max_depth }
    }

    pub fn top(&self) -> &Mat4 {
        // (The stack always holds at least one matrix: pops stop at depth 1.)
        self.stack.last().unwrap_or(&IDENTITY)
    }

    pub fn set_top(&mut self, m: Mat4) {
        if let Some(t) = self.stack.last_mut() {
            *t = m;
        }
    }
}

const IDENTITY: Mat4 = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

#[derive(Clone, Debug, PartialEq)]
pub struct Light {
    pub ambient: Vec4,
    pub diffuse: Vec4,
    pub specular: Vec4,
    /// Eye coordinates (transformed by the model-view matrix when specified).
    pub position: Vec4,
    /// Eye coordinates (transformed by the upper 3x3 of the model-view matrix).
    pub spot_direction: [f64; 3],
    pub spot_exponent: f64,
    pub spot_cutoff: f64,
    pub constant_attenuation: f64,
    pub linear_attenuation: f64,
    pub quadratic_attenuation: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub ambient: Vec4,
    pub diffuse: Vec4,
    pub specular: Vec4,
    pub emission: Vec4,
    pub shininess: f64,
    /// Color indexes (ambient, diffuse, specular) for color index lighting (state only).
    pub indexes: [f64; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub struct TexEnv {
    pub mode: u32,
    pub color: Vec4,
    pub combine_rgb: u32,
    pub combine_alpha: u32,
    pub src_rgb: [u32; 4],
    pub src_alpha: [u32; 4],
    pub operand_rgb: [u32; 4],
    /// ATI_envmap_bumpmap: `GL_BUMP_TARGET_ATI` (the unit whose coordinates the du / dv texels perturb).
    pub bump_target: u32,
    pub operand_alpha: [u32; 4],
    pub rgb_scale: f64,
    pub alpha_scale: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TexGenCoord {
    pub mode: u32,
    pub object_plane: Vec4,
    /// Eye coordinates (transformed by the inverse model-view matrix when specified).
    pub eye_plane: Vec4,
}

/// Bit of `GL_TEXTURE_1D`, `2D`, `3D`, `CUBE_MAP`, `RECTANGLE` in [`TexUnitFF::enabled`].
pub const TEX_TARGET_CAPS: [u32; 5] = [GL_TEXTURE_1D, GL_TEXTURE_2D, GL_TEXTURE_3D, GL_TEXTURE_CUBE_MAP, GL_TEXTURE_RECTANGLE];
/// Bit `i` of [`TexUnitFF::gen_enabled`].
pub const TEXGEN_CAPS: [u32; 4] = [GL_TEXTURE_GEN_S, GL_TEXTURE_GEN_T, GL_TEXTURE_GEN_R, GL_TEXTURE_GEN_Q];

#[derive(Clone, Debug)]
pub struct TexUnitFF {
    /// Enabled targets (`glEnable(GL_TEXTURE_1D/2D/3D/CUBE_MAP/RECTANGLE)` with this unit active): bit `i` is
    /// `TEX_TARGET_CAPS[i]`.
    pub enabled: u8,
    pub env: TexEnv,
    /// `GL_TEXTURE_FILTER_CONTROL` / `GL_TEXTURE_LOD_BIAS` (added to the texture object's bias).
    pub lod_bias: f64,
    /// `GL_POINT_SPRITE` / `GL_COORD_REPLACE`.
    pub coord_replace: bool,
    /// `glEnable(GL_TEXTURE_GEN_S/T/R/Q)`: bit 0 = S ... bit 3 = Q.
    pub gen_enabled: u8,
    pub gen: [TexGenCoord; 4],
    pub matrix: MatrixStack,
}

impl TexUnitFF {
    /// Whether the texture target capability `cap` is enabled on this unit.
    pub fn target_enabled(&self, cap: u32) -> bool {
        TEX_TARGET_CAPS.iter().position(|&c| c == cap).is_some_and(|i| self.enabled & (1 << i) != 0)
    }
}

pub fn default_light(i: usize) -> Light {
    let one = if i == 0 { [1.0, 1.0, 1.0, 1.0] } else { [0.0, 0.0, 0.0, 1.0] };
    Light {
        ambient: [0.0, 0.0, 0.0, 1.0],
        diffuse: one,
        specular: one,
        position: [0.0, 0.0, 1.0, 0.0],
        spot_direction: [0.0, 0.0, -1.0],
        spot_exponent: 0.0,
        spot_cutoff: 180.0,
        constant_attenuation: 1.0,
        linear_attenuation: 0.0,
        quadratic_attenuation: 0.0,
    }
}

pub fn default_material() -> Material {
    Material {
        ambient: [0.2, 0.2, 0.2, 1.0],
        diffuse: [0.8, 0.8, 0.8, 1.0],
        specular: [0.0, 0.0, 0.0, 1.0],
        emission: [0.0, 0.0, 0.0, 1.0],
        shininess: 0.0,
        indexes: [0.0, 1.0, 1.0],
    }
}

pub fn default_tex_env() -> TexEnv {
    TexEnv {
        mode: GL_MODULATE,
        color: [0.0; 4],
        combine_rgb: GL_MODULATE,
        combine_alpha: GL_MODULATE,
        // (Index 3: NV_texture_env_combine4's fourth argument.)
        src_rgb: [GL_TEXTURE, GL_PREVIOUS, GL_CONSTANT, GL_ZERO],
        src_alpha: [GL_TEXTURE, GL_PREVIOUS, GL_CONSTANT, GL_ZERO],
        operand_rgb: [GL_SRC_COLOR, GL_SRC_COLOR, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_COLOR],
        operand_alpha: [GL_SRC_ALPHA, GL_SRC_ALPHA, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA],
        rgb_scale: 1.0,
        alpha_scale: 1.0,
        bump_target: GL_TEXTURE0,
    }
}

pub fn default_tex_unit() -> TexUnitFF {
    let gen = |obj: Vec4| TexGenCoord { mode: GL_EYE_LINEAR, object_plane: obj, eye_plane: obj };
    TexUnitFF {
        enabled: 0,
        env: default_tex_env(),
        lod_bias: 0.0,
        coord_replace: false,
        gen_enabled: 0,
        gen: [gen([1.0, 0.0, 0.0, 0.0]), gen([0.0, 1.0, 0.0, 0.0]), gen([0.0; 4]), gen([0.0; 4])],
        matrix: MatrixStack::new(MAX_TEXTURE_STACK_DEPTH),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LightModel {
    pub ambient: Vec4,
    pub local_viewer: bool,
    pub two_side: bool,
    pub color_control: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Fog {
    pub mode: u32,
    pub density: f64,
    pub start: f64,
    pub end: f64,
    pub index: f64,
    pub color: Vec4,
    pub coord_src: u32,
    /// NV_fog_distance: `GL_FOG_DISTANCE_MODE_NV` (EYE_RADIAL_NV, EYE_PLANE, EYE_PLANE_ABSOLUTE_NV).
    pub distance: u32,
    /// SGIS_fog_function: the (eye distance, fog factor) points of GL_FOG_FUNC_SGIS, in order.
    pub func: Vec<[f64; 2]>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PointState {
    pub size_min: f64,
    pub size_max: f64,
    pub distance_attenuation: [f64; 3],
}

/// A change of the material by `glMaterial` between `glBegin` and `glEnd`: the per-vertex material record
/// (`FFVertexKey.vertexMaterials` layout, 2 x 20 floats) that applies from vertex `from` on.
#[derive(Clone, Debug, PartialEq)]
pub struct ImmMaterial {
    pub from: usize,
    pub rec: [f32; 40],
}

/// All fixed-function state. `version` increases on every change (built-in uniforms are refreshed from it).
#[derive(Clone, Debug)]
pub struct FFState {
    pub version: u64,
    pub matrix_mode: u32,
    pub modelview: MatrixStack,
    pub projection: MatrixStack,
    pub color_matrix: MatrixStack,
    /// Program matrices `GL_MATRIX0_ARB ..` (ARB_vertex_program `state.matrix.program[n]`).
    pub program_matrices: Vec<MatrixStack>,
    pub lights: Vec<Light>,
    pub light_model: LightModel,
    /// `[front, back]`.
    pub materials: [Material; 2],
    pub color_material_face: u32,
    pub color_material_mode: u32,
    pub shade_model: u32,
    /// ATI_envmap_bumpmap: `GL_BUMP_ROT_MATRIX_ATI` (2x2, row-major).
    pub bump_matrix: [f64; 4],
    pub fog: Fog,
    /// GL_SGIX_sprite (`sgix_sprite.rs`).
    pub sprite: crate::sgix_sprite::SpriteState,
    /// GL_SGIX_polynomial_ffd (`sgix_ffd.rs`).
    pub ffd: crate::sgix_ffd::FfdState,
    /// GL_NV_register_combiners state (`register_combiners.rs`).
    pub combiners: crate::register_combiners::RegCombinerState,
    pub alpha_func: u32,
    pub alpha_ref: f64,
    /// Eye coordinates.
    pub clip_planes: [Vec4; FF_MAX_CLIP_PLANES],
    pub point: PointState,
    pub tex_units: Vec<TexUnitFF>,
    /// The global compatibility capabilities that are enabled (the TS context's `enables` set restricted to
    /// `FF_CAPS`): see `compat::ff_attrib`.
    pub enables: BTreeSet<u32>,
    // -- glBegin / glEnd integration of glMaterial (immediate mode sets these through
    //    `Context::ff_begin` / `ff_take_imm_materials` / `ff_end`)
    pub in_begin_end: bool,
    pub pending_materials: Vec<(u32, u32, Vec<f64>)>,
    pub imm_materials: Vec<ImmMaterial>,
    /// Storage buffer binding of the per-vertex materials of the draw at `glEnd` (`FFVertexKey.vertexMaterials`).
    pub vertex_materials: Option<i64>,
    /// The current draw renders points / polygons (point sprite coordinate replacement; set by the draw path).
    pub drawing_points: bool,
    pub drawing_polygons: bool,
}

impl Default for FFState {
    fn default() -> Self {
        FFState {
            version: 1,
            matrix_mode: GL_MODELVIEW,
            modelview: MatrixStack::new(MAX_MODELVIEW_STACK_DEPTH),
            projection: MatrixStack::new(MAX_PROJECTION_STACK_DEPTH),
            color_matrix: MatrixStack::new(MAX_COLOR_MATRIX_STACK_DEPTH),
            program_matrices: (0..MAX_PROGRAM_MATRICES).map(|_| MatrixStack::new(MAX_PROGRAM_MATRIX_STACK_DEPTH)).collect(),
            lights: (0..FF_MAX_LIGHTS).map(default_light).collect(),
            light_model: LightModel { ambient: [0.2, 0.2, 0.2, 1.0], local_viewer: false, two_side: false, color_control: GL_SINGLE_COLOR },
            materials: [default_material(), default_material()],
            color_material_face: GL_FRONT_AND_BACK,
            color_material_mode: GL_AMBIENT_AND_DIFFUSE,
            shade_model: GL_SMOOTH,
            bump_matrix: [1.0, 0.0, 0.0, 1.0],
            sprite: crate::sgix_sprite::SpriteState::default(),
            ffd: crate::sgix_ffd::FfdState::default(),
            combiners: crate::register_combiners::RegCombinerState::default(),
            fog: Fog { mode: GL_EXP, density: 1.0, start: 0.0, end: 1.0, index: 0.0, color: [0.0; 4], coord_src: GL_FRAGMENT_DEPTH, distance: 0x855c, func: vec![[0.0, 1.0]] },
            alpha_func: GL_ALWAYS,
            alpha_ref: 0.0,
            clip_planes: [[0.0; 4]; FF_MAX_CLIP_PLANES],
            point: PointState { size_min: 0.0, size_max: 2048.0, distance_attenuation: [1.0, 0.0, 0.0] },
            tex_units: (0..FF_MAX_TEXTURE_UNITS).map(|_| default_tex_unit()).collect(),
            enables: BTreeSet::new(),
            in_begin_end: false,
            pending_materials: Vec::new(),
            imm_materials: Vec::new(),
            vertex_materials: None,
            drawing_points: false,
            drawing_polygons: false,
        }
    }
}

impl FFState {
    pub fn touch(&mut self) {
        self.version += 1;
    }

    /// Whether a global compatibility capability is enabled.
    pub fn enabled(&self, cap: u32) -> bool {
        self.enables.contains(&cap)
    }
}
