//! GL_NV_register_combiners and GL_NV_register_combiners2: the register combiner state and its commands. The
//! fixed-function fragment stage runs the combiners when `GL_REGISTER_COMBINERS_NV` is enabled (the shader is generated
//! in `gl-shader` from [`RegCombinerState::key`]).

use gl_shader::ff::{CombinerKey, CombinerPortion, CombinerStage, CombinerVar};

use crate::enums::*;
use crate::types::GLenum;
use crate::{Context, GlError, GlResult};

/// `GL_REGISTER_COMBINERS_NV`.
pub const REGISTER_COMBINERS_NV: GLenum = 0x8522;
/// `GL_PER_STAGE_CONSTANTS_NV` (NV_register_combiners2).
pub const PER_STAGE_CONSTANTS_NV: GLenum = 0x8535;
/// `GL_MAX_GENERAL_COMBINERS_NV`.
pub const MAX_GENERAL_COMBINERS_NV: u32 = 8;
const NUM_GENERAL_COMBINERS_NV: GLenum = 0x854E;
const COLOR_SUM_CLAMP_NV: GLenum = 0x854F;
const COMBINER0_NV: GLenum = 0x8550;
const VARIABLE_A_NV: GLenum = 0x8523;
const VARIABLE_G_NV: GLenum = 0x8529;
const CONSTANT_COLOR0_NV: GLenum = 0x852A;
const CONSTANT_COLOR1_NV: GLenum = 0x852B;
const PRIMARY_COLOR_NV: GLenum = 0x852C;
const SECONDARY_COLOR_NV: GLenum = 0x852D;
const SPARE0_NV: GLenum = 0x852E;
const SPARE1_NV: GLenum = 0x852F;
const DISCARD_NV: GLenum = 0x8530;
const E_TIMES_F_NV: GLenum = 0x8531;
const SPARE0_PLUS_SECONDARY_COLOR_NV: GLenum = 0x8532;
const UNSIGNED_IDENTITY_NV: GLenum = 0x8536;
const UNSIGNED_INVERT_NV: GLenum = 0x8537;
const EXPAND_NORMAL_NV: GLenum = 0x8538;
const EXPAND_NEGATE_NV: GLenum = 0x8539;
const HALF_BIAS_NORMAL_NV: GLenum = 0x853A;
const HALF_BIAS_NEGATE_NV: GLenum = 0x853B;
const SIGNED_IDENTITY_NV: GLenum = 0x853C;
const SIGNED_NEGATE_NV: GLenum = 0x853D;
const SCALE_BY_TWO_NV: GLenum = 0x853E;
const SCALE_BY_FOUR_NV: GLenum = 0x853F;
const SCALE_BY_ONE_HALF_NV: GLenum = 0x8540;
const BIAS_BY_NEGATIVE_ONE_HALF_NV: GLenum = 0x8541;
const COMBINER_INPUT_NV: GLenum = 0x8542;
const COMBINER_MAPPING_NV: GLenum = 0x8543;
const COMBINER_COMPONENT_USAGE_NV: GLenum = 0x8544;
const COMBINER_AB_DOT_PRODUCT_NV: GLenum = 0x8545;
const COMBINER_CD_DOT_PRODUCT_NV: GLenum = 0x8546;
const COMBINER_MUX_SUM_NV: GLenum = 0x8547;
const COMBINER_SCALE_NV: GLenum = 0x8548;
const COMBINER_BIAS_NV: GLenum = 0x8549;
const COMBINER_AB_OUTPUT_NV: GLenum = 0x854A;
const COMBINER_CD_OUTPUT_NV: GLenum = 0x854B;
const COMBINER_SUM_OUTPUT_NV: GLenum = 0x854C;
const GL_FOG_TOKEN: GLenum = 0x0B60;
const GL_TEXTURE0_TOKEN: GLenum = 0x84C0;
const GL_ZERO_TOKEN: GLenum = 0;
const GL_RGB_TOKEN: GLenum = 0x1907;
const GL_ALPHA_TOKEN: GLenum = 0x1906;
const GL_BLUE_TOKEN: GLenum = 0x1905;
/// The texture units a combiner input can name (`GL_TEXTURE0 .. GL_TEXTURE7`).
const COMBINER_TEXTURE_UNITS: u32 = 8;

fn var(input: GLenum, mapping: GLenum, usage: GLenum) -> CombinerVar {
    CombinerVar { input, mapping, usage }
}

/// One general combiner stage: its RGB and alpha portions and its own constant colors.
#[derive(Clone, Debug, PartialEq)]
pub struct StageState {
    pub rgb: CombinerPortion,
    pub alpha: CombinerPortion,
    pub consts: [[f32; 4]; 2],
}

/// The register combiner state of a context.
#[derive(Clone, Debug, PartialEq)]
pub struct RegCombinerState {
    pub enabled: bool,
    pub per_stage: bool,
    pub num_general: u32,
    pub clamp: bool,
    /// The global constant colors (`CONSTANT_COLOR0_NV`, `CONSTANT_COLOR1_NV`), used by the final stage always.
    pub consts: [[f32; 4]; 2],
    pub stages: Vec<StageState>,
    /// Variables A..G of the final stage.
    pub finals: [CombinerVar; 7],
}

impl Default for RegCombinerState {
    fn default() -> Self {
        let stages = (0..MAX_GENERAL_COMBINERS_NV as usize)
            .map(|i| {
                let (a, b) = if i == 0 { (PRIMARY_COLOR_NV, GL_TEXTURE0_TOKEN) } else { (GL_ZERO_TOKEN, GL_ZERO_TOKEN) };
                let rgb = CombinerPortion {
                    vars: [var(a, UNSIGNED_IDENTITY_NV, GL_RGB_TOKEN), var(b, UNSIGNED_IDENTITY_NV, GL_RGB_TOKEN), zero_var(GL_RGB_TOKEN), zero_var(GL_RGB_TOKEN)],
                    ab: DISCARD_NV,
                    cd: DISCARD_NV,
                    sum: SPARE0_NV,
                    scale: 0,
                    bias: 0,
                    ab_dot: false,
                    cd_dot: false,
                    mux: false,
                };
                let alpha = CombinerPortion {
                    vars: [var(a, UNSIGNED_IDENTITY_NV, GL_ALPHA_TOKEN), var(b, UNSIGNED_IDENTITY_NV, GL_ALPHA_TOKEN), zero_var(GL_ALPHA_TOKEN), zero_var(GL_ALPHA_TOKEN)],
                    ..rgb.clone()
                };
                StageState { rgb, alpha, consts: [[0.0; 4]; 2] }
            })
            .collect();
        RegCombinerState {
            enabled: false,
            per_stage: false,
            num_general: 1,
            clamp: true,
            consts: [[0.0; 4]; 2],
            stages,
            finals: [
                var(GL_FOG_TOKEN, UNSIGNED_IDENTITY_NV, GL_ALPHA_TOKEN),
                var(SPARE0_PLUS_SECONDARY_COLOR_NV, UNSIGNED_IDENTITY_NV, GL_RGB_TOKEN),
                var(GL_FOG_TOKEN, UNSIGNED_IDENTITY_NV, GL_RGB_TOKEN),
                zero_var(GL_RGB_TOKEN),
                zero_var(GL_RGB_TOKEN),
                zero_var(GL_RGB_TOKEN),
                var(SPARE0_NV, UNSIGNED_IDENTITY_NV, GL_ALPHA_TOKEN),
            ],
        }
    }
}

fn zero_var(usage: GLenum) -> CombinerVar {
    var(GL_ZERO_TOKEN, UNSIGNED_IDENTITY_NV, usage)
}

fn bits(c: [f32; 4]) -> [u32; 4] {
    c.map(f32::to_bits)
}

impl RegCombinerState {
    /// The combiner configuration of the fragment shader, `None` when the register combiners are disabled.
    pub fn key(&self) -> Option<CombinerKey> {
        if !self.enabled {
            return None;
        }
        Some(CombinerKey {
            stages: self
                .stages
                .iter()
                .take(self.num_general as usize)
                .map(|s| CombinerStage { rgb: s.rgb.clone(), alpha: s.alpha.clone(), consts: self.per_stage.then(|| [bits(s.consts[0]), bits(s.consts[1])]) })
                .collect(),
            finals: self.finals.clone(),
            consts: [bits(self.consts[0]), bits(self.consts[1])],
            clamp: self.clamp,
        })
    }
}

/// Whether `input` is a combiner input token of a general stage.
fn general_input(input: GLenum) -> bool {
    matches!(input, PRIMARY_COLOR_NV | SECONDARY_COLOR_NV | SPARE0_NV | SPARE1_NV | CONSTANT_COLOR0_NV | CONSTANT_COLOR1_NV | GL_ZERO_TOKEN | GL_FOG_TOKEN)
        || (GL_TEXTURE0_TOKEN..GL_TEXTURE0_TOKEN + COMBINER_TEXTURE_UNITS).contains(&input)
}

fn mapping_ok(m: GLenum) -> bool {
    (UNSIGNED_IDENTITY_NV..=SIGNED_NEGATE_NV).contains(&m)
}

fn output_ok(o: GLenum) -> bool {
    o == DISCARD_NV || o == SPARE0_NV || o == SPARE1_NV
}

fn stage_index(stage: GLenum) -> Option<usize> {
    (COMBINER0_NV..COMBINER0_NV + MAX_GENERAL_COMBINERS_NV).contains(&stage).then(|| (stage - COMBINER0_NV) as usize)
}

fn portion_alpha(portion: GLenum) -> Option<bool> {
    match portion {
        GL_RGB_TOKEN => Some(false),
        GL_ALPHA_TOKEN => Some(true),
        _ => None,
    }
}

fn var_index(variable: GLenum) -> Option<usize> {
    (VARIABLE_A_NV..=VARIABLE_G_NV).contains(&variable).then(|| (variable - VARIABLE_A_NV) as usize)
}

impl Context {
    /// `glCombinerParameter{f,i}[v]NV` (`params` are the values as `f64`).
    pub fn combiner_parameter(&mut self, pname: GLenum, params: &[f64]) -> GlResult<()> {
        const CMD: &str = "glCombinerParameterNV";
        self.compat_only(CMD)?;
        let st = &mut self.compat.ff.combiners;
        match pname {
            NUM_GENERAL_COMBINERS_NV => {
                let n = params[0];
                if n.fract() != 0.0 || !(1.0..=f64::from(MAX_GENERAL_COMBINERS_NV)).contains(&n) {
                    return Err(GlError::invalid_value(format!("{CMD}: NUM_GENERAL_COMBINERS_NV outside [1, {MAX_GENERAL_COMBINERS_NV}]")));
                }
                st.num_general = n as u32;
            }
            COLOR_SUM_CLAMP_NV => st.clamp = params[0] != 0.0,
            CONSTANT_COLOR0_NV | CONSTANT_COLOR1_NV => {
                let i = (pname - CONSTANT_COLOR0_NV) as usize;
                st.consts[i] = clamp4(params);
            }
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        }
        self.compat.ff.touch();
        Ok(())
    }

    /// `glCombinerStageParameterfvNV` (NV_register_combiners2): the constant colors of one general stage.
    pub fn combiner_stage_parameter(&mut self, stage: GLenum, pname: GLenum, params: &[f64]) -> GlResult<()> {
        const CMD: &str = "glCombinerStageParameterfvNV";
        self.compat_only(CMD)?;
        let Some(si) = stage_index(stage) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid stage"))) };
        if pname != CONSTANT_COLOR0_NV && pname != CONSTANT_COLOR1_NV {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid pname")));
        }
        self.compat.ff.combiners.stages[si].consts[(pname - CONSTANT_COLOR0_NV) as usize] = clamp4(params);
        self.compat.ff.touch();
        Ok(())
    }

    /// `glGetCombinerStageParameterfvNV`.
    pub fn get_combiner_stage_parameter(&self, stage: GLenum, pname: GLenum) -> GlResult<[f32; 4]> {
        const CMD: &str = "glGetCombinerStageParameterfvNV";
        self.compat_only(CMD)?;
        let Some(si) = stage_index(stage) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid stage"))) };
        if pname != CONSTANT_COLOR0_NV && pname != CONSTANT_COLOR1_NV {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid pname")));
        }
        Ok(self.compat.ff.combiners.stages[si].consts[(pname - CONSTANT_COLOR0_NV) as usize])
    }

    /// `glCombinerInputNV`.
    pub fn combiner_input(&mut self, stage: GLenum, portion: GLenum, variable: GLenum, input: GLenum, mapping: GLenum, usage: GLenum) -> GlResult<()> {
        const CMD: &str = "glCombinerInputNV";
        self.compat_only(CMD)?;
        let Some(si) = stage_index(stage) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid stage"))) };
        let Some(alpha) = portion_alpha(portion) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid portion"))) };
        let Some(vi) = var_index(variable).filter(|&v| v < 4) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid variable"))) };
        if !general_input(input) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid input")));
        }
        if !mapping_ok(mapping) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid mapping")));
        }
        let usage_ok = if alpha { usage == GL_ALPHA_TOKEN || usage == GL_BLUE_TOKEN } else { usage == GL_RGB_TOKEN || usage == GL_ALPHA_TOKEN };
        if !usage_ok {
            if [GL_RGB_TOKEN, GL_ALPHA_TOKEN, GL_BLUE_TOKEN].contains(&usage) {
                return Err(GlError::invalid_operation(format!("{CMD}: component usage does not match the portion")));
            }
            return Err(GlError::invalid_enum(format!("{CMD}: invalid component usage")));
        }
        if input == GL_FOG_TOKEN && usage == GL_ALPHA_TOKEN {
            return Err(GlError::invalid_operation(format!("{CMD}: FOG cannot use ALPHA in a general stage")));
        }
        let p = self.combiner_portion_mut(si, alpha);
        p.vars[vi] = var(input, mapping, usage);
        self.compat.ff.touch();
        Ok(())
    }

    fn combiner_portion_mut(&mut self, si: usize, alpha: bool) -> &mut CombinerPortion {
        let s = &mut self.compat.ff.combiners.stages[si];
        if alpha {
            &mut s.alpha
        } else {
            &mut s.rgb
        }
    }

    /// `glCombinerOutputNV`.
    #[allow(clippy::too_many_arguments)]
    pub fn combiner_output(&mut self, stage: GLenum, portion: GLenum, ab: GLenum, cd: GLenum, sum: GLenum, scale: GLenum, bias: GLenum, ab_dot: bool, cd_dot: bool, mux: bool) -> GlResult<()> {
        const CMD: &str = "glCombinerOutputNV";
        self.compat_only(CMD)?;
        let Some(si) = stage_index(stage) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid stage"))) };
        let Some(alpha) = portion_alpha(portion) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid portion"))) };
        if !output_ok(ab) || !output_ok(cd) || !output_ok(sum) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid output register")));
        }
        let regs: Vec<GLenum> = [ab, cd, sum].into_iter().filter(|&r| r != DISCARD_NV).collect();
        if regs.iter().enumerate().any(|(i, r)| regs[..i].contains(r)) {
            return Err(GlError::invalid_operation(format!("{CMD}: output registers must be distinct")));
        }
        if !matches!(scale, 0 | SCALE_BY_TWO_NV | SCALE_BY_FOUR_NV | SCALE_BY_ONE_HALF_NV) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid scale")));
        }
        if !matches!(bias, 0 | BIAS_BY_NEGATIVE_ONE_HALF_NV) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid bias")));
        }
        if bias == BIAS_BY_NEGATIVE_ONE_HALF_NV && (scale == SCALE_BY_FOUR_NV || scale == SCALE_BY_ONE_HALF_NV) {
            return Err(GlError::invalid_operation(format!("{CMD}: bias -1/2 cannot be combined with this scale")));
        }
        if alpha && (ab_dot || cd_dot) {
            return Err(GlError::invalid_value(format!("{CMD}: dot products are RGB only")));
        }
        let p = self.combiner_portion_mut(si, alpha);
        p.ab = ab;
        p.cd = cd;
        p.sum = sum;
        p.scale = scale;
        p.bias = bias;
        p.ab_dot = ab_dot;
        p.cd_dot = cd_dot;
        p.mux = mux;
        self.compat.ff.touch();
        Ok(())
    }

    /// `glFinalCombinerInputNV`.
    pub fn final_combiner_input(&mut self, variable: GLenum, input: GLenum, mapping: GLenum, usage: GLenum) -> GlResult<()> {
        const CMD: &str = "glFinalCombinerInputNV";
        self.compat_only(CMD)?;
        let Some(vi) = var_index(variable) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid variable"))) };
        let pseudo = input == E_TIMES_F_NV || input == SPARE0_PLUS_SECONDARY_COLOR_NV;
        if !pseudo && !general_input(input) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid input")));
        }
        if !mapping_ok(mapping) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid mapping")));
        }
        if ![GL_RGB_TOKEN, GL_ALPHA_TOKEN, GL_BLUE_TOKEN].contains(&usage) {
            return Err(GlError::invalid_enum(format!("{CMD}: invalid component usage")));
        }
        let g = vi == 6;
        let bad = (pseudo && (vi >= 4 || usage != GL_RGB_TOKEN))
            || (input == SPARE0_PLUS_SECONDARY_COLOR_NV && vi == 0)
            || (g && usage == GL_RGB_TOKEN)
            || (!g && usage == GL_BLUE_TOKEN);
        if bad {
            return Err(GlError::invalid_operation(format!("{CMD}: invalid input, usage and variable combination")));
        }
        self.compat.ff.combiners.finals[vi] = var(input, mapping, usage);
        self.compat.ff.touch();
        Ok(())
    }

    /// `glGetCombinerInputParameter{f,i}vNV` (the value as `f64`).
    pub fn get_combiner_input_parameter(&self, stage: GLenum, portion: GLenum, variable: GLenum, pname: GLenum) -> GlResult<f64> {
        const CMD: &str = "glGetCombinerInputParameterfvNV";
        self.compat_only(CMD)?;
        let Some(si) = stage_index(stage) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid stage"))) };
        let Some(alpha) = portion_alpha(portion) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid portion"))) };
        let Some(vi) = var_index(variable).filter(|&v| v < 4) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid variable"))) };
        let s = &self.compat.ff.combiners.stages[si];
        let v = if alpha { &s.alpha.vars[vi] } else { &s.rgb.vars[vi] };
        Ok(match pname {
            COMBINER_INPUT_NV => f64::from(v.input),
            COMBINER_MAPPING_NV => f64::from(v.mapping),
            COMBINER_COMPONENT_USAGE_NV => f64::from(v.usage),
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        })
    }

    /// `glGetCombinerOutputParameter{f,i}vNV`.
    pub fn get_combiner_output_parameter(&self, stage: GLenum, portion: GLenum, pname: GLenum) -> GlResult<f64> {
        const CMD: &str = "glGetCombinerOutputParameterfvNV";
        self.compat_only(CMD)?;
        let Some(si) = stage_index(stage) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid stage"))) };
        let Some(alpha) = portion_alpha(portion) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid portion"))) };
        let s = &self.compat.ff.combiners.stages[si];
        let p = if alpha { &s.alpha } else { &s.rgb };
        Ok(match pname {
            COMBINER_AB_OUTPUT_NV => f64::from(p.ab),
            COMBINER_CD_OUTPUT_NV => f64::from(p.cd),
            COMBINER_SUM_OUTPUT_NV => f64::from(p.sum),
            COMBINER_SCALE_NV => f64::from(p.scale),
            COMBINER_BIAS_NV => f64::from(p.bias),
            COMBINER_AB_DOT_PRODUCT_NV => f64::from(u8::from(p.ab_dot)),
            COMBINER_CD_DOT_PRODUCT_NV => f64::from(u8::from(p.cd_dot)),
            COMBINER_MUX_SUM_NV => f64::from(u8::from(p.mux)),
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        })
    }

    /// `glGetFinalCombinerInputParameter{f,i}vNV`.
    pub fn get_final_combiner_input_parameter(&self, variable: GLenum, pname: GLenum) -> GlResult<f64> {
        const CMD: &str = "glGetFinalCombinerInputParameterfvNV";
        self.compat_only(CMD)?;
        let Some(vi) = var_index(variable) else { return Err(GlError::invalid_enum(format!("{CMD}: invalid variable"))) };
        let v = &self.compat.ff.combiners.finals[vi];
        Ok(match pname {
            COMBINER_INPUT_NV => f64::from(v.input),
            COMBINER_MAPPING_NV => f64::from(v.mapping),
            COMBINER_COMPONENT_USAGE_NV => f64::from(v.usage),
            _ => return Err(GlError::invalid_enum(format!("{CMD}: invalid pname"))),
        })
    }

    /// `glEnable` / `glDisable` of `GL_REGISTER_COMBINERS_NV` and `GL_PER_STAGE_CONSTANTS_NV`.
    pub(crate) fn register_combiners_set_cap(&mut self, cap: GLenum, on: bool) -> Option<GlResult<()>> {
        if !self.is_compat() {
            return None;
        }
        match cap {
            REGISTER_COMBINERS_NV => self.compat.ff.combiners.enabled = on,
            PER_STAGE_CONSTANTS_NV => self.compat.ff.combiners.per_stage = on,
            _ => return None,
        }
        self.compat.ff.touch();
        Some(Ok(()))
    }

    /// `glIsEnabled` of the register combiner capabilities.
    pub(crate) fn register_combiners_is_enabled(&self, cap: GLenum) -> Option<bool> {
        if !self.is_compat() {
            return None;
        }
        match cap {
            REGISTER_COMBINERS_NV => Some(self.compat.ff.combiners.enabled),
            PER_STAGE_CONSTANTS_NV => Some(self.compat.ff.combiners.per_stage),
            _ => None,
        }
    }
}

fn clamp4(params: &[f64]) -> [f32; 4] {
    let mut c = [0f32; 4];
    for (i, v) in c.iter_mut().enumerate() {
        *v = params.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0) as f32;
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_follows_the_enable_and_the_general_stage_count() {
        let mut st = RegCombinerState::default();
        assert!(st.key().is_none());
        st.enabled = true;
        let k = st.key().unwrap();
        assert_eq!(k.stages.len(), 1);
        assert!(k.stages[0].consts.is_none());
        st.num_general = 3;
        st.per_stage = true;
        let k = st.key().unwrap();
        assert_eq!(k.stages.len(), 3);
        assert!(k.stages[2].consts.is_some());
        assert!(k.clamp);
    }
}
