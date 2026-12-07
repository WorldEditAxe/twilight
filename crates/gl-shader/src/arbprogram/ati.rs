//! ATI_fragment_shader: shader objects recorded between glBeginFragmentShaderATI and glEndFragmentShaderATI (with the
//! validation rules of the specification and of Mesa's atifragshader.c), and their translation into compatibility GLSL.
//! Ports `src/gl/arbprogram/ati.ts`.

use crate::jsnum;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

const REG_0: i64 = 0x8921;
const REG_5: i64 = 0x8926;
const CON_0: i64 = 0x8941;
const CON_7: i64 = 0x8948;
const TEXTURE0: i64 = 0x84c0;
const TEXTURE7: i64 = 0x84c7;
const PRIMARY_COLOR: i64 = 0x8577;
const SECONDARY_INTERPOLATOR: i64 = 0x896d;
const SWIZZLE_STR: i64 = 0x8976;
const SWIZZLE_STQ_DQ: i64 = 0x8979;
const MOV: i64 = 0x8961;
const ADD: i64 = 0x8963;
const MUL: i64 = 0x8964;
const SUB: i64 = 0x8965;
const DOT3: i64 = 0x8966;
const DOT4: i64 = 0x8967;
const MAD: i64 = 0x8968;
const LERP: i64 = 0x8969;
const CND: i64 = 0x896a;
const CND0: i64 = 0x896b;
const DOT2_ADD: i64 = 0x896c;
const GL_NONE: i64 = 0;
const GL_ZERO: i64 = 0;
const GL_ONE: i64 = 1;
const GL_RED: i64 = 0x1903;
const GL_GREEN: i64 = 0x1904;
const GL_BLUE: i64 = 0x1905;
const GL_ALPHA: i64 = 0x1906;
const INVALID_ENUM: i64 = 0x500;
const INVALID_OPERATION: i64 = 0x502;
const SAT: i64 = 0x40;

/// `MOD_SCALE[mod]`: the scale of a destination modifier (without SAT), undefined for invalid modifiers.
fn mod_scale(m: i64) -> Option<f64> {
    Some(match m {
        0 => 1.0,
        1 => 2.0,
        2 => 4.0,
        4 => 8.0,
        8 => 0.5,
        0x10 => 0.25,
        0x20 => 0.125,
        _ => return None,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct AtiArg {
    pub src: i64,
    pub rep: i64,
    pub r#mod: i64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct AtiAlu {
    pub op: i64,
    pub dst: i64,
    pub mask: i64,
    pub r#mod: i64,
    pub args: Vec<AtiArg>,
}
/// One instruction slot: a color and / or an alpha operation executed together.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AtiSlot {
    pub color: Option<AtiAlu>,
    pub alpha: Option<AtiAlu>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct AtiTexOp {
    pub sample: bool,
    pub dst: i64,
    pub coord: i64,
    pub swizzle: i64,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AtiPass {
    pub tex: Vec<AtiTexOp>,
    pub alu: Vec<AtiSlot>,
}

/// A recorded shader. The TS object also holds the compiled GL program (`program`); the GL layer keeps that
/// next to this value, only the cache key is kept here.
#[derive(Clone, Debug)]
pub struct AtiShader {
    pub name: i64,
    pub passes: Vec<AtiPass>,
    pub valid: bool,
    /// Constants set while the shader was defined (local constants); others read the global value.
    pub local_const: Vec<Option<Vec<f64>>>,
    pub version: i64,
    pub program_key: String,
}

impl AtiShader {
    pub fn new(name: i64) -> AtiShader {
        AtiShader { name, passes: vec![], valid: false, local_const: vec![None; 8], version: 1, program_key: String::new() }
    }
    pub fn constant(&self, i: usize, global: &[f32]) -> Vec<f64> {
        if let Some(Some(c)) = self.local_const.get(i) {
            return c.clone();
        }
        (i * 4..i * 4 + 4).filter_map(|k| global.get(k)).map(|&x| x as f64).collect()
    }
}

/// An error of a recorded operation: the GL error code and its message.
pub type AtiError = (i64, &'static str);

pub struct AtiRecorder {
    /// 0: first pass texture ops, 1: first pass arithmetic, 2: second pass texture ops, 3: second pass arithmetic.
    cur_pass: i64,
    passes: Vec<AtiPass>,
    last_optype: Option<bool>,
    regs_assigned: [i64; 2],
    swizzlerq: i64,
    interp_in_pass1: bool,
    local_const: Vec<Option<Vec<f64>>>,
    shader: Rc<RefCell<AtiShader>>,
}

impl AtiRecorder {
    pub fn new(shader: Rc<RefCell<AtiShader>>) -> AtiRecorder {
        AtiRecorder {
            cur_pass: 0,
            passes: vec![AtiPass::default(), AtiPass::default()],
            last_optype: None,
            regs_assigned: [0, 0],
            swizzlerq: 0,
            interp_in_pass1: false,
            local_const: vec![None; 8],
            shader,
        }
    }

    /// Errors leave the instruction out (Mesa).
    pub fn invalidate(&mut self) {}

    pub fn set_constant(&mut self, i: usize, v: Vec<f64>) {
        if i < self.local_const.len() {
            self.local_const[i] = Some(v);
        }
    }

    /// glPassTexCoordATI / glSampleMapATI. Returns an error or None.
    pub fn tex_op(&mut self, sample: bool, dst: i64, coord: i64, swizzle: i64) -> Option<AtiError> {
        if !(REG_0..=REG_5).contains(&dst) {
            return Some((INVALID_ENUM, "invalid dst"));
        }
        let is_reg = (REG_0..=REG_5).contains(&coord);
        if !is_reg && !(TEXTURE0..=TEXTURE7).contains(&coord) {
            return Some((INVALID_ENUM, "invalid coord"));
        }
        let pass = if self.cur_pass == 1 { 2 } else { self.cur_pass };
        if pass > 2 {
            return Some((INVALID_OPERATION, "texture operations after the second pass"));
        }
        if self.regs_assigned[(pass >> 1) as usize] & (1 << (dst - REG_0)) != 0 {
            return Some((INVALID_OPERATION, "register already written in this pass"));
        }
        if pass == 0 && is_reg {
            return Some((INVALID_OPERATION, "register coordinates in the first pass"));
        }
        if !(SWIZZLE_STR..=SWIZZLE_STQ_DQ).contains(&swizzle) {
            return Some((INVALID_ENUM, "invalid swizzle"));
        }
        if (swizzle & 1) != 0 && is_reg {
            return Some((INVALID_OPERATION, "q swizzles of a register"));
        }
        if !is_reg {
            let t = coord - TEXTURE0;
            let prev = (self.swizzlerq >> (t * 2)) & 3;
            let cur = (swizzle & 1) + 1;
            if prev != 0 && prev != cur {
                return Some((INVALID_OPERATION, "r and q swizzles of the same coordinate set"));
            }
            self.swizzlerq |= cur << (t * 2);
        }
        self.cur_pass = pass;
        self.regs_assigned[(pass >> 1) as usize] |= 1 << (dst - REG_0);
        self.passes[(pass >> 1) as usize].tex.push(AtiTexOp { sample, dst: dst - REG_0, coord, swizzle });
        None
    }

    fn check_arg(alpha: bool, a: &AtiArg) -> Option<AtiError> {
        let s = a.src;
        if !((CON_0..=CON_7).contains(&s)
            || (REG_0..=REG_5).contains(&s)
            || s == GL_ZERO
            || s == GL_ONE
            || s == PRIMARY_COLOR
            || s == SECONDARY_INTERPOLATOR)
        {
            return Some((INVALID_ENUM, "invalid argument"));
        }
        if ![GL_NONE, GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA].contains(&a.rep) {
            return Some((INVALID_ENUM, "invalid argument replication"));
        }
        if a.r#mod & !0xf != 0 {
            return Some((INVALID_ENUM, "invalid argument modifier"));
        }
        if s == SECONDARY_INTERPOLATOR && (a.rep == GL_ALPHA || (alpha && a.rep == GL_NONE)) {
            return Some((INVALID_OPERATION, "the secondary interpolator has no alpha"));
        }
        None
    }

    /// glColorFragmentOp*ATI / glAlphaFragmentOp*ATI.
    pub fn alu_op(&mut self, alpha: bool, op: i64, dst: i64, mask: i64, mod_: i64, raw_args: &[[i64; 3]]) -> Option<AtiError> {
        let new_pass = if self.cur_pass == 0 {
            1
        } else if self.cur_pass == 2 {
            3
        } else {
            self.cur_pass
        };
        let pi = (new_pass >> 1) as usize;
        let mut n = self.passes[pi].alu.len();
        let optype = alpha;
        {
            let p = &self.passes[pi];
            if !optype || self.last_optype == Some(optype) || n == 0 || (alpha && p.alu[n - 1].alpha.is_some()) {
                if n > 7 {
                    return Some((INVALID_OPERATION, "too many instructions in the pass"));
                }
                n += 1;
            }
        }
        let color_op = self.passes[pi].alu.get(n - 1).and_then(|s| s.color.as_ref()).map_or(0, |c| c.op);
        if !(REG_0..=REG_5).contains(&dst) {
            return Some((INVALID_ENUM, "invalid dst"));
        }
        if mod_scale(mod_ & !SAT).is_none() {
            return Some((INVALID_ENUM, "invalid dst modifier"));
        }
        if !alpha && (mask & !7) != 0 {
            return Some((INVALID_ENUM, "invalid dst mask"));
        }
        if op != MOV && !(ADD..=DOT2_ADD).contains(&op) {
            return Some((INVALID_ENUM, "invalid op"));
        }
        let nargs = if op == MOV {
            1
        } else if [MAD, LERP, CND, CND0, DOT2_ADD].contains(&op) {
            3
        } else {
            2
        };
        if raw_args.len() != nargs {
            return Some((INVALID_OPERATION, "wrong number of arguments"));
        }
        if alpha
            && ((op == DOT2_ADD && color_op != DOT2_ADD)
                || (op == DOT3 && color_op != DOT3)
                || (op == DOT4 && color_op != DOT4)
                || (op != DOT4 && color_op == DOT4))
        {
            return Some((INVALID_OPERATION, "an alpha dot product needs the same color operation"));
        }
        let args: Vec<AtiArg> = raw_args.iter().map(|&[src, rep, m]| AtiArg { src, rep, r#mod: m }).collect();
        if !alpha && op == DOT4 && args.iter().any(|a| a.src == SECONDARY_INTERPOLATOR && (a.rep == GL_ALPHA || a.rep == GL_NONE)) {
            return Some((INVALID_OPERATION, "DOT4 of the secondary interpolator"));
        }
        for a in &args {
            if let Some(e) = Self::check_arg(alpha, a) {
                return Some(e);
            }
        }
        if args.len() == 3 {
            let (a, b, c) = (args[0].src, args[1].src, args[2].src);
            let con = |x: i64| (CON_0..=CON_7).contains(&x);
            if con(a) && con(b) && con(c) && a != b && a != c && b != c {
                return Some((INVALID_OPERATION, "three different constants"));
            }
        }
        self.cur_pass = new_pass;
        self.last_optype = Some(optype);
        if new_pass == 1 && args.iter().any(|a| a.src == PRIMARY_COLOR || a.src == SECONDARY_INTERPOLATOR) {
            self.interp_in_pass1 = true;
        }
        let alu = AtiAlu { op, dst: dst - REG_0, mask: if alpha { 8 } else if mask != 0 { mask } else { 7 }, r#mod: mod_, args };
        let p = &mut self.passes[pi];
        if n > p.alu.len() {
            p.alu.push(AtiSlot::default());
        }
        if alpha {
            p.alu[n - 1].alpha = Some(alu);
        } else {
            p.alu[n - 1].color = Some(alu);
        }
        None
    }

    /// glEndFragmentShaderATI: stores the shader; returns an error message or None.
    pub fn end(&mut self) -> Option<&'static str> {
        let mut s = self.shader.borrow_mut();
        s.version += 1;
        s.local_const = self.local_const.clone();
        let mut err: Option<&'static str> = None;
        if self.interp_in_pass1 && self.cur_pass > 1 {
            err = Some("the primary / secondary color is used in the first of two passes");
        }
        if self.cur_pass == 0 || self.cur_pass == 2 {
            s.valid = false;
            s.passes = vec![];
            return Some("a pass without arithmetic instructions");
        }
        s.passes = if self.cur_pass > 1 { self.passes.clone() } else { vec![self.passes[0].clone()] };
        s.valid = true;
        err
    }
}

/// Sampler target of a texture unit sampled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtiTarget {
    T1D,
    T2D,
    T3D,
    Cube,
    Rect,
}

#[derive(Clone, Debug, Default)]
pub struct AtiGLSLOptions {
    /// Sampler target of each texture unit sampled (None / absent: no enabled texture, black).
    pub targets: HashMap<i64, Option<AtiTarget>>,
    /// Fog mode (0 = fog disabled).
    pub fog: i64,
}

const C3: [char; 4] = ['r', 'g', 'b', 'a'];

fn arg_expr(a: &AtiArg, alpha: bool) -> String {
    let s0 = a.src;
    let mut v = if (REG_0..=REG_5).contains(&s0) {
        format!("r{}", s0 - REG_0)
    } else if (CON_0..=CON_7).contains(&s0) {
        format!("_ati_const[{}]", s0 - CON_0)
    } else if s0 == PRIMARY_COLOR {
        "gl_Color".to_string()
    } else if s0 == SECONDARY_INTERPOLATOR {
        "gl_SecondaryColor".to_string()
    } else if s0 == GL_ONE {
        "vec4(1.0)".to_string()
    } else {
        "vec4(0.0)".to_string()
    };
    if a.rep != GL_NONE {
        v = format!("vec4({}.{})", v, C3.get((a.rep - GL_RED) as usize).copied().unwrap_or('r'));
    } else if alpha {
        v = format!("vec4({}.a)", v);
    }
    if a.r#mod & 2 != 0 {
        v = format!("(vec4(1.0) - {})", v);
    }
    if a.r#mod & 8 != 0 {
        v = format!("({} - vec4(0.5))", v);
    }
    if a.r#mod & 1 != 0 {
        v = format!("(2.0 * {})", v);
    }
    if a.r#mod & 4 != 0 {
        v = format!("(-{})", v);
    }
    v
}

fn op_expr(alu: &AtiAlu, alpha: bool) -> String {
    let wide = alpha && ![DOT3, DOT4, DOT2_ADD].contains(&alu.op);
    let a: Vec<String> = alu.args.iter().map(|x| arg_expr(x, wide)).collect();
    let g = |i: usize| a.get(i).map_or("undefined", |s| s.as_str());
    match alu.op {
        MOV => g(0).to_string(),
        ADD => format!("{} + {}", g(0), g(1)),
        MUL => format!("{} * {}", g(0), g(1)),
        SUB => format!("{} - {}", g(0), g(1)),
        DOT3 => format!("vec4(dot({}.rgb, {}.rgb))", g(0), g(1)),
        DOT4 => format!("vec4(dot({}, {}))", g(0), g(1)),
        MAD => format!("{} * {} + {}", g(0), g(1), g(2)),
        LERP => format!("{a} * {b} + (vec4(1.0) - {a}) * {c}", a = g(0), b = g(1), c = g(2)),
        CND => format!("mix({}, {}, greaterThan({}, vec4(0.5)))", g(1), g(0), g(2)),
        CND0 => format!("mix({}, {}, greaterThanEqual({}, vec4(0.0)))", g(1), g(0), g(2)),
        DOT2_ADD => format!("vec4({a}.r * {b}.r + {a}.g * {b}.g + {c}.b)", a = g(0), b = g(1), c = g(2)),
        _ => "vec4(0.0)".to_string(),
    }
}

fn result_expr(alu: &AtiAlu, alpha: bool) -> String {
    let mut v = format!("({})", op_expr(alu, alpha));
    let scale = mod_scale(alu.r#mod & !SAT).unwrap_or(1.0);
    if scale != 1.0 {
        v = format!("({} * {})", v, jsnum::to_fixed(scale, 3));
    }
    if alu.r#mod & SAT != 0 {
        v = format!("clamp({}, 0.0, 1.0)", v);
    }
    v
}

pub fn ati_shader_to_glsl(s: &AtiShader, o: &AtiGLSLOptions) -> String {
    let mut decls: Vec<String> = vec!["uniform vec4 _ati_const[8];".into()];
    let mut l: Vec<String> = Vec::new();
    l.push("  vec4 r0 = vec4(0.0), r1 = vec4(0.0), r2 = vec4(0.0), r3 = vec4(0.0), r4 = vec4(0.0), r5 = vec4(0.0);".into());
    let mut declared: Vec<i64> = Vec::new();
    for pass in &s.passes {
        // Texture operations of the pass read the registers of the previous pass.
        let mut writes: Vec<String> = Vec::new();
        for t in &pass.tex {
            let is_reg = t.coord >= REG_0;
            let c = if is_reg { format!("r{}", t.coord - REG_0) } else { format!("gl_TexCoord[{}]", t.coord - TEXTURE0) };
            let sw = t.swizzle - SWIZZLE_STR;
            let coord = if sw == 0 {
                format!("vec4({}.xyz, 1.0)", c)
            } else if sw == 1 {
                format!("vec4({}.xyw, 1.0)", c)
            } else if sw == 2 {
                format!("vec4({c}.xy / {c}.z, 1.0 / {c}.z, 1.0)", c = c)
            } else {
                format!("vec4({c}.xy / {c}.w, 1.0 / {c}.w, 1.0)", c = c)
            };
            let mut v = coord.clone();
            if t.sample {
                let target = o.targets.get(&t.dst).copied().flatten();
                match target {
                    None => v = "vec4(0.0, 0.0, 0.0, 1.0)".into(),
                    Some(target) => {
                        if !declared.contains(&t.dst) {
                            declared.push(t.dst);
                            let ty = match target {
                                AtiTarget::T1D => "sampler1D",
                                AtiTarget::T2D => "sampler2D",
                                AtiTarget::T3D => "sampler3D",
                                AtiTarget::Cube => "samplerCube",
                                AtiTarget::Rect => "sampler2DRect",
                            };
                            decls.push(format!("layout(binding = {d}) uniform {ty} _ati_tex{d};", d = t.dst, ty = ty));
                        }
                        let smp = format!("_ati_tex{}", t.dst);
                        let tc = format!("_t{}", writes.len());
                        l.push(format!("  vec4 {} = {};", tc, coord));
                        v = match target {
                            AtiTarget::T1D => format!("texture1D({}, {}.x)", smp, tc),
                            AtiTarget::T2D => format!("texture2D({}, {}.xy)", smp, tc),
                            AtiTarget::T3D => format!("texture3D({}, {}.xyz)", smp, tc),
                            AtiTarget::Cube => format!("textureCube({}, {}.xyz)", smp, tc),
                            AtiTarget::Rect => format!("texture2DRect({}, {}.xy)", smp, tc),
                        };
                    }
                }
            }
            let tmp = format!("_w{}_{}", t.dst, writes.len());
            l.push(format!("  vec4 {} = {};", tmp, v));
            writes.push(format!("r{} = {};", t.dst, tmp));
        }
        if !writes.is_empty() {
            l.push(format!("  {}", writes.join(" ")));
        }
        // Arithmetic: each slot reads the registers before its color and alpha operations write them.
        for slot in &pass.alu {
            let mut w: Vec<String> = Vec::new();
            if let Some(color) = &slot.color {
                let t = format!("_c{}", l.len());
                l.push(format!("  vec4 {} = {};", t, result_expr(color, false)));
                let comps: String = (0..3).filter(|i| color.mask & (1 << i) != 0).map(|i| "rgb".as_bytes()[i] as char).collect();
                w.push(format!("r{}.{} = {}.{};", color.dst, comps, t, comps));
                // A color DOT4 writes the alpha too (its alpha operation must be DOT4 as well).
                if color.op == DOT4 && slot.alpha.is_none() {
                    w.push(format!("r{}.a = {}.a;", color.dst, t));
                }
            }
            if let Some(alpha) = &slot.alpha {
                let t = format!("_a{}", l.len());
                l.push(format!("  vec4 {} = {};", t, result_expr(alpha, true)));
                w.push(format!("r{}.a = {}.a;", alpha.dst, t));
            }
            l.push(format!("  {}", w.join(" ")));
        }
    }
    l.push("  vec4 col = r0;".into());
    if o.fog != 0 {
        let c = "abs(gl_FogFragCoord)";
        let f = if o.fog == 0x2601 {
            format!("(gl_Fog.end - {}) * gl_Fog.scale", c)
        } else if o.fog == 0x0800 {
            format!("exp(-gl_Fog.density * {})", c)
        } else {
            format!("exp(-(gl_Fog.density * {c}) * (gl_Fog.density * {c}))", c = c)
        };
        l.push(format!("  col.rgb = mix(gl_Fog.color.rgb, col.rgb, clamp({}, 0.0, 1.0));", f));
    }
    l.push("  gl_FragColor = col;".into());
    format!("#version 460 compatibility\n// ATI_fragment_shader {}\n{}\nvoid main() {{\n{}\n}}\n", s.name, decls.join("\n"), l.join("\n"))
}
