//! Binding parsers of the ARB assembly parser (vertex / fragment attribute, state, program parameter, constant and
//! result bindings). Part of `src/gl/arbprogram/parse.ts` (split out of `parse.rs`).

use super::parse::{PResult, Parser};
use super::parse_tables::*;
use super::parse_types::*;
use crate::jsnum;

fn cap(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

impl<'o> Parser<'o> {
    pub(crate) fn opt_index(&mut self, max: usize, what: &str, dflt: Option<usize>) -> PResult<usize> {
        if !self.is("[", 0) {
            return match dflt {
                None => self.fail_here(format!("{} requires an index", what)),
                Some(d) => Ok(d),
            };
        }
        self.next();
        let t = self.peek(0).clone();
        let i = self.int_tok()?;
        if i >= max as f64 {
            return self.fail(format!("{} index {} out of range", what, jsnum::fmt(i)), &t);
        }
        self.expect("]")?;
        Ok(i as usize)
    }
    pub(crate) fn req_index(&mut self, max: usize, what: &str) -> PResult<usize> {
        self.opt_index(max, what, None)
    }
    fn face_opt(&mut self) -> &'static str {
        if self.is(".", 0) && (self.peek(1).s == "front" || self.peek(1).s == "back") {
            self.next();
            return if self.next().s == "front" { "front" } else { "back" };
        }
        "front"
    }

    /// `.primary` / `.secondary` after `color`: true for secondary.
    fn color_secondary(&mut self) -> bool {
        let mut sec = false;
        if self.is(".", 0) && (self.peek(1).s == "primary" || self.peek(1).s == "secondary") {
            self.next();
            sec = self.next().s == "secondary";
        }
        sec
    }

    /// vertex.* / fragment.* attribute binding (after the 'vertex' / 'fragment' token): (expr, key).
    pub(crate) fn attrib_binding(&mut self, first: &Tok) -> PResult<(String, String)> {
        self.expect(".")?;
        let t = self.ident()?;
        let r = |e: &str, k: &str| Ok((e.to_string(), k.to_string()));
        if self.kind == ArbKind::Vp && first.s == "vertex" {
            match t.s.as_str() {
                "position" => {
                    self.conventional.insert("position".into());
                    return r("gl_Vertex", "position");
                }
                "normal" => {
                    self.conventional.insert("normal".into());
                    return r("vec4(gl_Normal, 1.0)", "normal");
                }
                "fogcoord" => {
                    self.conventional.insert("fogcoord".into());
                    return r("vec4(gl_FogCoord, 0.0, 0.0, 1.0)", "fogcoord");
                }
                "color" => {
                    let sec = self.color_secondary();
                    self.conventional.insert(if sec { "color.secondary" } else { "color.primary" }.into());
                    return if sec { r("gl_SecondaryColor", "color.secondary") } else { r("gl_Color", "color.primary") };
                }
                "texcoord" => {
                    let n = self.opt_index(ARB_LIMITS.max_tex_coords, "vertex.texcoord", Some(0))?;
                    self.conventional.insert(format!("texcoord{}", n));
                    return Ok((format!("gl_MultiTexCoord{}", n), format!("texcoord{}", n)));
                }
                "attrib" => {
                    let n = self.req_index(ARB_LIMITS.max_attribs, "vertex.attrib")?;
                    self.generic.insert(n);
                    if n > 0 {
                        self.prog.generic_attribs.insert(n);
                    }
                    let expr = if n == 0 { "gl_Vertex".to_string() } else { format!("_arb_attrib{}", n) };
                    return Ok((expr, format!("attrib{}", n)));
                }
                "weight" | "matrixindex" => {
                    return self.fail(format!("vertex.{} requires ARB_vertex_blend / ARB_matrix_palette", t.s), &t);
                }
                _ => {}
            }
        } else if self.kind == ArbKind::Fp && first.s == "fragment" {
            match t.s.as_str() {
                "color" => {
                    let sec = self.color_secondary();
                    return if sec { r("gl_SecondaryColor", "color.secondary") } else { r("gl_Color", "color.primary") };
                }
                "texcoord" => {
                    let n = self.opt_index(ARB_LIMITS.max_tex_coords, "fragment.texcoord", Some(0))?;
                    return Ok((format!("gl_TexCoord[{}]", n), format!("texcoord{}", n)));
                }
                "fogcoord" => return r("vec4(gl_FogFragCoord, 0.0, 0.0, 1.0)", "fogcoord"),
                "position" => return r("gl_FragCoord", "position"),
                _ => {}
            }
        }
        self.fail(format!("invalid attribute binding '{}.{}'", first.s, t.s), &t)
    }

    /// state.matrix...: the rows selected, as GLSL expressions.
    fn matrix_rows(&mut self, allow_range: bool) -> PResult<Vec<ParamValue>> {
        self.expect(".")?;
        let name_tok = self.ident()?;
        let m: String;
        let mut prog_idx: Option<usize> = None;
        let key: String;
        match name_tok.s.as_str() {
            "modelview" => {
                self.opt_index(1, "state.matrix.modelview (ARB_vertex_blend)", Some(0))?;
                m = "gl_ModelViewMatrix".into();
                key = "modelview".into();
            }
            "projection" => {
                m = "gl_ProjectionMatrix".into();
                key = "projection".into();
            }
            "mvp" => {
                m = "gl_ModelViewProjectionMatrix".into();
                key = "mvp".into();
            }
            "texture" => {
                let n = self.opt_index(ARB_LIMITS.max_tex_coords, "state.matrix.texture", Some(0))?;
                m = format!("gl_TextureMatrix#[{}]", n);
                key = format!("texture{}", n);
            }
            "program" => {
                let i = self.req_index(ARB_LIMITS.max_program_matrices, "state.matrix.program")?;
                prog_idx = Some(i);
                m = String::new();
                key = format!("program{}", i);
            }
            _ => return self.fail(format!("invalid matrix '{}'", name_tok.s), &name_tok),
        }
        let mut modi = 0usize;
        let mut mod_name = String::new();
        if self.is(".", 0) && matches!(self.peek(1).s.as_str(), "inverse" | "transpose" | "invtrans") {
            self.next();
            mod_name = self.next().s;
            modi = match mod_name.as_str() {
                "inverse" => 1,
                "transpose" => 2,
                _ => 3,
            };
        }
        let mut lo = 0usize;
        let mut hi = 3usize;
        if self.is(".", 0) && self.peek(1).s == "row" {
            self.next();
            self.next();
            self.expect("[")?;
            let t0 = self.peek(0).clone();
            let l = self.int_tok()?;
            if l > 3.0 {
                return self.fail("matrix row out of range", &t0);
            }
            lo = l as usize;
            hi = lo;
            if self.is("..", 0) {
                if !allow_range {
                    return self.fail_here("a row range is only allowed in parameter arrays");
                }
                self.next();
                let t1 = self.peek(0).clone();
                let h = self.int_tok()?;
                if h > 3.0 || h < lo as f64 {
                    return self.fail("invalid matrix row range", &t1);
                }
                hi = h as usize;
            }
            self.expect("]")?;
        } else if !allow_range {
            return self.fail_here("a whole matrix needs a parameter array");
        }
        let sfx = ["", "Inverse", "Transpose", "InverseTranspose"][modi];
        let mexpr = if let Some(pi) = prog_idx {
            format!("_arb_progmat[{}]", pi * 4 + modi)
        } else if m.contains('#') {
            m.replacen('#', sfx, 1)
        } else {
            format!("{}{}", m, sfx)
        };
        let mut out = Vec::new();
        for r in lo..=hi {
            out.push(ParamValue::State {
                expr: format!("vec4({m}[0][{r}], {m}[1][{r}], {m}[2][{r}], {m}[3][{r}])", m = mexpr, r = r),
                key: format!("matrix.{}.{}.row{}", key, mod_name, r),
            });
        }
        Ok(out)
    }

    /// state.* (after 'state'): one or more values (matrix rows when allowed).
    pub(crate) fn state_binding(&mut self, allow_range: bool) -> PResult<Vec<ParamValue>> {
        self.expect(".")?;
        let t = self.ident()?;
        let one = |expr: String, key: String| -> PResult<Vec<ParamValue>> { Ok(vec![ParamValue::State { expr, key }]) };
        let vp = self.kind == ArbKind::Vp;
        let fp = self.kind == ArbKind::Fp;
        match t.s.as_str() {
            "material" => {
                let face = self.face_opt();
                self.expect(".")?;
                let prop = self.ident()?;
                let mm = format!("gl_{}Material", cap(face));
                if matches!(prop.s.as_str(), "ambient" | "diffuse" | "specular" | "emission") {
                    return one(format!("{}.{}", mm, prop.s), format!("material.{}.{}", face, prop.s));
                }
                if prop.s == "shininess" {
                    return one(format!("vec4({}.shininess, 0.0, 0.0, 1.0)", mm), format!("material.{}.shininess", face));
                }
                return self.fail(format!("invalid material property '{}'", prop.s), &prop);
            }
            "light" => {
                let n = self.req_index(ARB_LIMITS.max_lights, "state.light")?;
                self.expect(".")?;
                let prop = self.ident()?;
                let l = format!("gl_LightSource[{}]", n);
                match prop.s.as_str() {
                    "ambient" | "diffuse" | "specular" | "position" => {
                        return one(format!("{}.{}", l, prop.s), format!("light{}.{}", n, prop.s));
                    }
                    "attenuation" => {
                        return one(
                            format!("vec4({l}.constantAttenuation, {l}.linearAttenuation, {l}.quadraticAttenuation, {l}.spotExponent)", l = l),
                            format!("light{}.attenuation", n),
                        );
                    }
                    "half" => return one(format!("_arb_half({})", n), format!("light{}.half", n)),
                    "spot" => {
                        self.expect(".")?;
                        let d = self.ident()?;
                        if d.s != "direction" {
                            return self.fail(format!("invalid light property 'spot.{}'", d.s), &d);
                        }
                        return one(format!("vec4({l}.spotDirection, {l}.spotCosCutoff)", l = l), format!("light{}.spot", n));
                    }
                    _ => {}
                }
                return self.fail(format!("invalid light property '{}'", prop.s), &prop);
            }
            "lightmodel" => {
                if self.is(".", 0) && self.peek(1).s == "ambient" {
                    self.next();
                    self.next();
                    return one("gl_LightModel.ambient".into(), "lightmodel.ambient".into());
                }
                let face = self.face_opt();
                self.expect(".")?;
                let prop = self.ident()?;
                if prop.s != "scenecolor" {
                    return self.fail(format!("invalid light model property '{}'", prop.s), &prop);
                }
                return one(format!("gl_{}LightModelProduct.sceneColor", cap(face)), format!("lightmodel.{}.scenecolor", face));
            }
            "lightprod" => {
                let n = self.req_index(ARB_LIMITS.max_lights, "state.lightprod")?;
                let face = self.face_opt();
                self.expect(".")?;
                let prop = self.ident()?;
                if !matches!(prop.s.as_str(), "ambient" | "diffuse" | "specular") {
                    return self.fail(format!("invalid light product property '{}'", prop.s), &prop);
                }
                return one(format!("gl_{}LightProduct[{}].{}", cap(face), n, prop.s), format!("lightprod{}.{}.{}", n, face, prop.s));
            }
            "texgen" if vp => {
                let n = self.opt_index(ARB_LIMITS.max_tex_coords, "state.texgen", Some(0))?;
                self.expect(".")?;
                let space = self.ident()?;
                if space.s != "eye" && space.s != "object" {
                    return self.fail(format!("invalid texgen plane '{}'", space.s), &space);
                }
                self.expect(".")?;
                let c = self.ident()?;
                if !matches!(c.s.as_str(), "s" | "t" | "r" | "q") {
                    return self.fail(format!("invalid texgen coordinate '{}'", c.s), &c);
                }
                return one(
                    format!("gl_{}Plane{}[{}]", if space.s == "eye" { "Eye" } else { "Object" }, c.s.to_uppercase(), n),
                    format!("texgen{}.{}.{}", n, space.s, c.s),
                );
            }
            "fog" => {
                self.expect(".")?;
                let prop = self.ident()?;
                if prop.s == "color" {
                    return one("gl_Fog.color".into(), "fog.color".into());
                }
                if prop.s == "params" {
                    return one("vec4(gl_Fog.density, gl_Fog.start, gl_Fog.end, gl_Fog.scale)".into(), "fog.params".into());
                }
                return self.fail(format!("invalid fog property '{}'", prop.s), &prop);
            }
            "clip" if vp => {
                let n = self.req_index(ARB_LIMITS.max_clip_planes, "state.clip")?;
                self.expect(".")?;
                let prop = self.ident()?;
                if prop.s != "plane" {
                    return self.fail(format!("invalid clip property '{}'", prop.s), &prop);
                }
                return one(format!("gl_ClipPlane[{}]", n), format!("clip{}", n));
            }
            "point" if vp => {
                self.expect(".")?;
                let prop = self.ident()?;
                if prop.s == "size" {
                    return one("vec4(gl_Point.size, gl_Point.sizeMin, gl_Point.sizeMax, gl_Point.fadeThresholdSize)".into(), "point.size".into());
                }
                if prop.s == "attenuation" {
                    return one(
                        "vec4(gl_Point.distanceConstantAttenuation, gl_Point.distanceLinearAttenuation, gl_Point.distanceQuadraticAttenuation, 1.0)"
                            .into(),
                        "point.attenuation".into(),
                    );
                }
                return self.fail(format!("invalid point property '{}'", prop.s), &prop);
            }
            "texenv" if fp => {
                let n = self.opt_index(ARB_LIMITS.max_tex_units, "state.texenv", Some(0))?;
                self.expect(".")?;
                let prop = self.ident()?;
                if prop.s != "color" {
                    return self.fail(format!("invalid texenv property '{}'", prop.s), &prop);
                }
                return one(format!("gl_TextureEnvColor[{}]", n), format!("texenv{}", n));
            }
            "depth" => {
                self.expect(".")?;
                let prop = self.ident()?;
                if prop.s != "range" {
                    return self.fail(format!("invalid depth property '{}'", prop.s), &prop);
                }
                return one("vec4(gl_DepthRange.near, gl_DepthRange.far, gl_DepthRange.diff, 1.0)".into(), "depth.range".into());
            }
            "matrix" => return self.matrix_rows(allow_range),
            _ => {}
        }
        self.fail(format!("invalid state '{}'", t.s), &t)
    }

    /// program.env[...] / program.local[...] (after 'program').
    pub(crate) fn program_params(&mut self, allow_range: bool) -> PResult<Vec<ParamValue>> {
        self.expect(".")?;
        let t = self.ident()?;
        if t.s != "env" && t.s != "local" {
            return self.fail(format!("invalid program parameter '{}'", t.s), &t);
        }
        let env = t.s == "env";
        let max = if env { ARB_LIMITS.max_env } else { ARB_LIMITS.max_local } as f64;
        self.expect("[")?;
        let t0 = self.peek(0).clone();
        let lo = self.int_tok()?;
        let mut hi = lo;
        if lo >= max {
            return self.fail(format!("program.{} index {} out of range", t.s, jsnum::fmt(lo)), &t0);
        }
        if self.is("..", 0) {
            if !allow_range {
                return self.fail_here("a parameter range is only allowed in parameter arrays");
            }
            self.next();
            let t1 = self.peek(0).clone();
            hi = self.int_tok()?;
            if hi >= max || hi < lo {
                return self.fail("invalid parameter range", &t1);
            }
        }
        self.expect("]")?;
        Ok((lo as usize..=hi as usize).map(|i| if env { ParamValue::Env(i) } else { ParamValue::Local(i) }).collect())
    }

    fn signed_number(&mut self) -> PResult<f64> {
        let mut sign = 1.0;
        if self.is("-", 0) || self.is("+", 0) {
            sign = if self.next().s == "-" { -1.0 } else { 1.0 };
        }
        let t = self.peek(0).clone();
        if t.t != TokKind::Num {
            return self.fail_here(format!("expected a number but found '{}'", t.s));
        }
        self.next();
        Ok(sign * t.v)
    }
    /// { a, b, c, d } (1 to 4 values: missing y, z = 0, w = 1).
    pub(crate) fn const_vector(&mut self) -> PResult<ParamValue> {
        self.expect("{")?;
        let mut v = vec![self.signed_number()?];
        while self.is(",", 0) && v.len() < 4 {
            self.next();
            v.push(self.signed_number()?);
        }
        self.expect("}")?;
        Ok(ParamValue::Const([v[0], v.get(1).copied().unwrap_or(0.0), v.get(2).copied().unwrap_or(0.0), v.get(3).copied().unwrap_or(1.0)]))
    }

    /// A parameter binding of a PARAM declaration (single, or array items when allow_range).
    pub(crate) fn param_items(&mut self, allow_range: bool) -> PResult<Vec<ParamValue>> {
        let t = self.peek(0).clone();
        if t.t == TokKind::Id && t.s == "state" {
            self.next();
            return self.state_binding(allow_range);
        }
        if t.t == TokKind::Id && t.s == "program" {
            self.next();
            return self.program_params(allow_range);
        }
        if self.is("{", 0) {
            return Ok(vec![self.const_vector()?]);
        }
        if t.t == TokKind::Num || self.is("-", 0) || self.is("+", 0) {
            let x = self.signed_number()?;
            return Ok(vec![ParamValue::Const([x, x, x, x])]);
        }
        self.fail_here(format!("invalid parameter binding '{}'", t.s))
    }

    /// Result binding (after 'result'): the GLSL output variable.
    pub(crate) fn result_binding(&mut self) -> PResult<String> {
        self.expect(".")?;
        let t = self.ident()?;
        if self.kind == ArbKind::Vp {
            match t.s.as_str() {
                "position" => return Ok("gl_Position".into()),
                "fogcoord" => return Ok("gl_FogFragCoord".into()),
                "pointsize" => return Ok("gl_PointSize".into()),
                "texcoord" => {
                    let n = self.opt_index(ARB_LIMITS.max_tex_coords, "result.texcoord", Some(0))?;
                    return Ok(format!("gl_TexCoord[{}]", n));
                }
                // NV_vertex_program2: clip distances (the .x component counts).
                "clip" if self.vp_nv() => {
                    let n = self.req_index(NV_LIMITS.max_clip_distances, "result.clip")?;
                    return Ok(format!("gl_ClipDistance[{}]", n));
                }
                "color" => {
                    let mut front = true;
                    let mut sec = false;
                    if self.is(".", 0) && (self.peek(1).s == "front" || self.peek(1).s == "back") {
                        self.next();
                        front = self.next().s == "front";
                    }
                    if self.is(".", 0) && (self.peek(1).s == "primary" || self.peek(1).s == "secondary") {
                        self.next();
                        sec = self.next().s == "secondary";
                    }
                    return Ok(format!("gl_{}{}Color", if front { "Front" } else { "Back" }, if sec { "Secondary" } else { "" }));
                }
                _ => {}
            }
        } else {
            match t.s.as_str() {
                "depth" => return Ok("gl_FragDepth".into()),
                "color" => {
                    if self.is("[", 0) {
                        if !self.prog.options.contains("ARB_draw_buffers") {
                            return self.fail_here("result.color[n] requires OPTION ARB_draw_buffers");
                        }
                        let n = self.req_index(ARB_LIMITS.max_draw_buffers, "result.color")?;
                        return Ok(format!("gl_FragData[{}]", n));
                    }
                    // With the draw buffers option, result.color is color 0 (not written to every draw buffer).
                    return Ok(if self.prog.options.contains("ARB_draw_buffers") { "gl_FragData[0]" } else { "gl_FragColor" }.into());
                }
                _ => {}
            }
        }
        self.fail(format!("invalid result binding 'result.{}'", t.s), &t)
    }
}
