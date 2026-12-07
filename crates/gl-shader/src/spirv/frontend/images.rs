//! Images: image instructions. Ports `src/spirv/frontend/images.ts`.
use crate::builtins::calls::emit_builtin_call;
use crate::builtins::sparse::sparse_lookup_parts;
use crate::consteval::{ConstScalar, ConstVal};
use crate::spirv::spirv::{ImageOperands, Instruction, Op};
use crate::translator::base_types::GatherLod;
use crate::translator::stage_types::SpirvEnv;
use crate::translator::symbols::EV;
use crate::types::{vec, GType, SamplerDim, ScalarKind};

use super::base::SpirvFrontend;
use super::ir::*;
use super::subgroup_int64::wrap_err;

#[derive(Default)]
pub(crate) struct ImgOperands {
    pub(crate) bias: Option<u32>,
    pub(crate) lod: Option<u32>,
    pub(crate) dx: Option<u32>,
    pub(crate) dy: Option<u32>,
    pub(crate) offset: Option<u32>,
    /// ConstOffsets: a constant array of four 2-component offsets, one for each texel of a gather.
    pub(crate) offsets: Option<u32>,
    pub(crate) sample: Option<u32>,
    pub(crate) min_lod: Option<u32>,
}

fn int_scalar() -> GType {
    GType::Scalar(ScalarKind::Int)
}

impl SpirvFrontend {
    // -- images ------------------------------------------------------------------------

    fn img_ev(&mut self, vid: u32) -> R<EV> {
        let code = self.operand_code(vid)?;
        let t = self.type_of(vid)?;
        Ok(EV::new(code, self.gtype(t)?))
    }

    fn int_ev(&mut self, vid: u32) -> R<EV> {
        let t = self.type_of(vid)?;
        if self.scalar_kind_of(t) == Some(ScalarKind::Int) {
            return self.img_ev(vid);
        }
        let code = format!("{}({})", self.wt_kind(t, ScalarKind::Int)?, self.operand_code(vid)?);
        Ok(EV::new(code, vec(ScalarKind::Int, self.comp_count(t)? as u32)))
    }

    /// The offset operand of a sampling instruction. A constant keeps its value, so that the lookup can tell whether WGSL can
    /// take it as an argument; any other offset (VK_KHR_maintenance8 lets `Offset` be a runtime value) is applied by hand.
    fn offset_ev(&mut self, vid: u32) -> R<EV> {
        fn flat(v: &CVal, out: &mut Vec<ConstScalar>) {
            match v {
                CVal::A(a) => a.iter().for_each(|x| flat(x, out)),
                CVal::S(s) => out.push(s.clone()),
            }
        }
        let mut e = self.int_ev(vid)?;
        if let Some(c) = self.consts.get(&vid) {
            if !c.spec {
                let mut v = Vec::new();
                flat(&c.v, &mut v);
                e.const_val = Some(ConstVal { ty: e.ty.clone(), v });
            }
        }
        Ok(e)
    }

    /// The code of the value `vid` as floats.
    pub(crate) fn float_code(&mut self, vid: u32) -> R<String> {
        Ok(self.float_ev(vid)?.code)
    }

    fn float_ev(&mut self, vid: u32) -> R<EV> {
        let t = self.type_of(vid)?;
        if self.scalar_kind_of(t) == Some(ScalarKind::Float) {
            return self.img_ev(vid);
        }
        let code = format!("{}({})", self.wt_kind(t, ScalarKind::Float)?, self.operand_code(vid)?);
        Ok(EV::new(code, vec(ScalarKind::Float, self.comp_count(t)? as u32)))
    }

    /// Image operands.
    pub(crate) fn img_operands(&self, w: &crate::spirv::spirv::Words, start: usize) -> R<ImgOperands> {
        let mut r = ImgOperands::default();
        if start >= w.len() {
            return Ok(r);
        }
        let mask = w[start];
        let mut k = start + 1;
        let next = |k: &mut usize| {
            // (a missing operand word is `undefined`: the operand is absent)
            let v = w.get(*k).copied();
            *k += 1;
            v
        };
        if mask & ImageOperands::Bias != 0 {
            r.bias = next(&mut k);
        }
        if mask & ImageOperands::Lod != 0 {
            r.lod = next(&mut k);
        }
        if mask & ImageOperands::Grad != 0 {
            r.dx = next(&mut k);
            r.dy = next(&mut k);
        }
        if mask & ImageOperands::ConstOffset != 0 {
            r.offset = next(&mut k);
        }
        if mask & ImageOperands::Offset != 0 {
            r.offset = next(&mut k);
        }
        if mask & ImageOperands::ConstOffsets != 0 {
            r.offsets = next(&mut k);
        }
        if mask & ImageOperands::Sample != 0 {
            r.sample = next(&mut k);
        }
        // MinLod: the ARB_sparse_texture_clamp lookups (texture*ClampARB).
        if mask & ImageOperands::MinLod != 0 {
            r.min_lod = next(&mut k);
        }
        Ok(r)
    }

    pub(crate) fn emit_image(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        // Sparse lookups (ARB_sparse_texture2): operands like the plain instruction, a { code, texel } result.
        let op = sparse_op(ins.op).unwrap_or(ins.op);
        let sparse = sparse_op(ins.op).is_some();
        let write = op == Op::ImageWrite;
        let rt = if write { 0 } else { w[0] };
        let id = if write { 0 } else { w[1] };
        let img_id = if write { w[0] } else { w[2] };
        let h = self.handle_of(img_id)?;
        if h.handles.first().is_some_and(|x| x.is_bindless()) {
            return self.emit_bindless_image(ins, op, sparse, &h);
        }
        // An element of a pooled array of textures is a layer of the one texture array its elements share: the lookup is that of an
        // array texture (the layer follows the image's own coordinate), made once whatever index picks the element.
        let pool = self.pool_layer_of(&h)?;
        let mut gt = h.gt.clone();
        // `gt as SamplerType`: the sampler fields of an image type read as the same names.
        // (The dimension and arrayness of the image the instruction names: the layer of a pooled element is not in its coordinates.)
        let (dim, arrayed) = match &gt {
            GType::Sampler(s) => (s.dim, s.arrayed),
            GType::Image(i) => (i.dim, i.arrayed),
            _ => (SamplerDim::D2, false),
        };
        if pool.is_some() && dim != SamplerDim::Buffer {
            if let GType::Sampler(s) = &mut gt {
                s.arrayed = true;
            }
        }
        let mut s_ev = EV::new("", gt.clone());
        if pool.is_some() {
            s_ev.handles = Some(h.handles[..1].to_vec());
        } else {
            s_ev.handles = Some(h.handles.clone());
            if let Some(d) = &h.dyn_ {
                s_ev.dyn_index = Some(d.clone());
                s_ev.dyn_per = Some(1);
            }
        }
        let mut name: String;
        let mut args: Vec<EV> = vec![s_ev];
        match op {
            Op::ImageSampleImplicitLod | Op::ImageSampleExplicitLod | Op::ImageSampleDrefImplicitLod | Op::ImageSampleDrefExplicitLod
            | Op::ImageSampleProjImplicitLod | Op::ImageSampleProjExplicitLod | Op::ImageSampleProjDrefImplicitLod
            | Op::ImageSampleProjDrefExplicitLod => {
                if pool.is_some() && matches!(op, Op::ImageSampleProjImplicitLod | Op::ImageSampleProjExplicitLod | Op::ImageSampleDrefImplicitLod | Op::ImageSampleDrefExplicitLod | Op::ImageSampleProjDrefImplicitLod | Op::ImageSampleProjDrefExplicitLod) {
                    return fail("a projective or depth comparison lookup of a pooled array of textures");
                }
                let dref = op == Op::ImageSampleDrefImplicitLod
                    || op == Op::ImageSampleDrefExplicitLod
                    || op == Op::ImageSampleProjDrefImplicitLod
                    || op == Op::ImageSampleProjDrefExplicitLod;
                let proj = op >= Op::ImageSampleProjImplicitLod && op <= Op::ImageSampleProjDrefExplicitLod;
                let o = self.img_operands(w, if dref { 5 } else { 4 })?;
                let coord_id = w[3];
                let mut p = self.float_ev(coord_id)?;
                let mut separate_ref: Option<EV> = None;
                let cs = coord_size(dim);
                let need = cs + if arrayed { 1 } else { 0 };
                let ct = self.type_of(coord_id)?;
                let pc = self.comp_count(ct)?;
                let tmp = self.tr.fresh("p");
                self.emit(&format!("let {tmp} = {};", p.code));
                let c = |i: i64| if pc == 1 { tmp.clone() } else { format!("{tmp}.{}", swz(i as usize)) };
                let first = |n: i64| {
                    if n == pc {
                        tmp.clone()
                    } else if n == 1 {
                        c(0)
                    } else {
                        format!("{tmp}.{}", swz_prefix(n as usize))
                    }
                };
                if dref {
                    let r = self.operand_code(w[4])?;
                    if proj {
                        let second = if cs == 1 { "0.0f".to_string() } else { c(1) };
                        p = EV::new(format!("vec4<f32>({}, {second}, {r}, {})", c(0), c(cs)), vec(ScalarKind::Float, 4));
                    } else if dim == SamplerDim::Cube && arrayed {
                        p = EV::new(first(4), vec(ScalarKind::Float, 4));
                        separate_ref = Some(EV::new(r, GType::Scalar(ScalarKind::Float)));
                    } else if dim == SamplerDim::D1 && !arrayed {
                        p = EV::new(format!("vec3<f32>({}, 0.0f, {r})", c(0)), vec(ScalarKind::Float, 3));
                    } else {
                        p = EV::new(format!("vec{}<f32>({}, {r})", need + 1, first(need)), vec(ScalarKind::Float, (need + 1) as u32));
                    }
                } else if proj {
                    p = EV::new(format!("vec{}<f32>({}, {})", cs + 1, first(cs), c(cs)), vec(ScalarKind::Float, (cs + 1) as u32));
                } else if let Some(layer) = &pool {
                    p = EV::new(format!("vec{}<f32>({}, f32({layer}))", cs + 1, first(cs)), vec(ScalarKind::Float, (cs + 1) as u32));
                } else {
                    p = EV::new(first(need), vec(ScalarKind::Float, need as u32));
                }
                args.push(p);
                if let Some(s) = separate_ref {
                    args.push(s);
                }
                let base = if proj { "textureProj" } else { "texture" };
                if o.min_lod.is_some() && (proj || o.lod.is_some()) {
                    return fail("minimum LOD clamp with projective or explicit-LOD lookups");
                }
                if let Some(dx) = o.dx {
                    name = format!("{base}Grad");
                    let (a, b) = (self.float_ev(dx)?, self.float_ev(o.dy.unwrap_or(0))?);
                    args.push(a);
                    args.push(b);
                    if let Some(off) = o.offset {
                        name.push_str("Offset");
                        args.push(self.offset_ev(off)?);
                    }
                    if let Some(ml) = o.min_lod {
                        name.push_str("ClampARB");
                        args.push(self.float_ev(ml)?);
                    }
                } else if let Some(lod) = o.lod {
                    name = if proj { "textureProjLod".to_string() } else { "textureLod".to_string() };
                    args.push(self.float_ev(lod)?);
                    if let Some(off) = o.offset {
                        name.push_str("Offset");
                        args.push(self.offset_ev(off)?);
                    }
                } else {
                    name = base.to_string();
                    if let Some(off) = o.offset {
                        name.push_str("Offset");
                        args.push(self.offset_ev(off)?);
                    }
                    if let Some(ml) = o.min_lod {
                        name.push_str("ClampARB");
                        args.push(self.float_ev(ml)?);
                    }
                    if let Some(b) = o.bias {
                        args.push(self.float_ev(b)?);
                    }
                    if op == Op::ImageSampleExplicitLod || op == Op::ImageSampleDrefExplicitLod || op == Op::ImageSampleProjExplicitLod
                        || op == Op::ImageSampleProjDrefExplicitLod
                    {
                        return fail("explicit-LOD sampling without Lod or Grad operand");
                    }
                }
            }
            Op::ImageFetch => {
                let o = self.img_operands(w, 4)?;
                let ce = self.int_ev(w[3])?;
                let n = if dim == SamplerDim::Buffer { 1 } else { coord_size(dim) + if arrayed { 1 } else { 0 } };
                let at = self.trim_ev(&ce, n);
                args.push(match &pool {
                    Some(layer) if dim != SamplerDim::Buffer => EV::new(format!("vec{}<i32>({}, {layer})", n + 1, at.code), vec(ScalarKind::Int, (n + 1) as u32)),
                    _ => at,
                });
                name = "texelFetch".to_string();
                if dim != SamplerDim::Rect && dim != SamplerDim::Buffer {
                    if let Some(s) = o.sample {
                        args.push(self.int_ev(s)?);
                    } else if let Some(l) = o.lod {
                        args.push(self.int_ev(l)?);
                    } else {
                        args.push(EV::new("0i", int_scalar()));
                    }
                }
                if let Some(off) = o.offset {
                    name = "texelFetchOffset".to_string();
                    args.push(self.int_ev(off)?);
                }
            }
            Op::ImageGather | Op::ImageDrefGather => {
                if h.handles.first().is_some_and(|x| x.smp.is_empty()) {
                    return fail("a gather of an integer texture that has no sampler (the stages have more samplers than WebGPU has)");
                }
                let o = self.img_operands(w, 5)?;
                let fe = self.float_ev(w[3])?;
                let at = self.trim_ev(&fe, coord_size(dim) + if arrayed { 1 } else { 0 });
                args.push(match &pool {
                    Some(layer) => EV::new(format!("vec{}<f32>({}, f32({layer}))", coord_size(dim) + 1, at.code), vec(ScalarKind::Float, (coord_size(dim) + 1) as u32)),
                    None => at,
                });
                name = "textureGather".to_string();
                // SPV_AMD_texture_gather_bias_lod: the gather is made at the level the operand says (see `Translator::gather_lod`).
                if let Some(lod) = o.lod {
                    self.tr.gather_lod = Some(GatherLod::Explicit(self.float_ev(lod)?.code));
                } else if let Some(bias) = o.bias {
                    self.tr.gather_lod = Some(GatherLod::Bias(self.float_ev(bias)?.code));
                }
                // The four offsets of a ConstOffsets gather, as the array `textureGatherOffsets` takes.
                let offsets = match o.offsets {
                    Some(c) => {
                        let code = self.operand_code(c)?;
                        Some(EV::new(code, GType::Array(std::rc::Rc::new(vec(ScalarKind::Int, 2)), 4)))
                    }
                    None => None,
                };
                if op == Op::ImageDrefGather {
                    args.push(self.float_ev(w[4])?);
                    if let Some(a) = offsets {
                        name = "textureGatherOffsets".to_string();
                        args.push(a);
                    } else if let Some(off) = o.offset {
                        name = "textureGatherOffset".to_string();
                        args.push(self.int_ev(off)?);
                    }
                } else {
                    let comp = self.const_int(w[4])?;
                    if let Some(a) = offsets {
                        name = "textureGatherOffsets".to_string();
                        args.push(a);
                    } else if let Some(off) = o.offset {
                        name = "textureGatherOffset".to_string();
                        args.push(self.int_ev(off)?);
                    }
                    let mut e = EV::new(format!("{}i", crate::jsnum::fmt(comp)), int_scalar());
                    e.const_val = Some(ConstVal { ty: int_scalar(), v: vec![ConstScalar::Num(comp)] });
                    args.push(e);
                }
            }
            // Vulkan environment: subpassLoad, the input attachment's texel at the fragment's pixel (`gl_SubpassCoord`, which the linker
            // sets to the invocation's pixel, or to the middle of the pixels of a fragment coarser than one).
            Op::ImageRead if self.env == SpirvEnv::Vulkan && matches!(gt, GType::Sampler(_)) => {
                name = "texelFetch".to_string();
                if self.builtin_inputs.insert("gl_SubpassCoord".to_string()) {
                    self.global_decls.push("var<private> gl_SubpassCoord: vec2<f32>;".to_string());
                }
                args.push(EV::new("vec2<i32>(gl_SubpassCoord)".to_string(), vec(ScalarKind::Int, 2)));
                let o = self.img_operands(w, 4)?;
                match o.sample {
                    Some(sample) => args.push(self.int_ev(sample)?),
                    None => args.push(EV::new("0i", int_scalar())),
                }
            }
            Op::ImageRead => {
                name = "imageLoad".to_string();
                args.push(self.int_ev(w[3])?);
                // Multisample images: the Sample image operand.
                let o = self.img_operands(w, 4)?;
                if let Some(s) = o.sample {
                    args.push(self.int_ev(s)?);
                }
            }
            Op::ImageWrite => {
                name = "imageStore".to_string();
                args.push(self.int_ev(w[1])?);
                let o = self.img_operands(w, 3)?;
                if let Some(s) = o.sample {
                    args.push(self.int_ev(s)?);
                }
                let tt = self.type_of(w[2])?;
                // (A texel of more than four components is a long vector, an array, see `long_vectors`: the image takes its first four.)
                let long = match self.t(tt)? {
                    SType::Array { len, .. } => Some(len.clamp(1, 4)),
                    _ => None,
                };
                let n = long.unwrap_or(self.comp_count(tt)?);
                let GType::Image(it) = &gt else { return Err(crate::error::CompileError::internal("Cannot read properties of undefined (reading 's')")) };
                let k = it.s.scalar();
                if self.wide_image(self.type_of(img_id)?) {
                    // A 64-bit integer image: the value (the first component of a vector) in the two words of the texel.
                    let c = self.operand_code(w[2])?;
                    let v = if n == 1 && long.is_none() { c } else { format!("({c})[0]") };
                    let texel = if k == ScalarKind::Int { format!("vec4<i32>(bitcast<vec2<i32>>({v}), 0i, 0i)") } else { format!("vec4<u32>({v}, 0u, 0u)") };
                    args.push(EV::new(texel, vec(k, 4)));
                    let mut pre: Vec<String> = Vec::new();
                    let r = emit_builtin_call(&mut self.tr, &name, &args, 0, &mut pre, &[]).map_err(|e| wrap_err(&name, e))?;
                    if r.is_none() {
                        return fail(format!("unsupported image operation {name}"));
                    }
                    for l in &pre {
                        self.emit(l);
                    }
                    return Ok(());
                }
                let mut texel = self.as_kind(w[2], k)?;
                if let Some(m) = long {
                    let ws = if k == ScalarKind::Float { "f32" } else if k == ScalarKind::Int { "i32" } else { "u32" };
                    let items: Vec<String> = (0..m).map(|i| format!("({texel})[{i}]")).collect();
                    texel = if m == 1 { items[0].clone() } else { format!("vec{m}<{ws}>({})", items.join(", ")) };
                }
                if n < 4 {
                    let ws = if k == ScalarKind::Float { "f32" } else if k == ScalarKind::Int { "i32" } else { "u32" };
                    let z = if k == ScalarKind::Float { "0.0f" } else if k == ScalarKind::Int { "0i" } else { "0u" };
                    let one = if k == ScalarKind::Float { "1.0f" } else if k == ScalarKind::Int { "1i" } else { "1u" };
                    let mut parts = vec![texel.clone()];
                    parts.extend([z, z, one].iter().skip((n - 1).max(0) as usize).map(|s| s.to_string()));
                    texel = format!("vec4<{ws}>({})", parts.join(", "));
                }
                args.push(EV::new(texel, vec(k, 4)));
            }
            Op::ImageQuerySizeLod => {
                name = "textureSize".to_string();
                args.push(self.int_ev(w[3])?);
            }
            Op::ImageQuerySize => {
                name = if matches!(gt, GType::Image(_)) { "imageSize" } else { "textureSize" }.to_string();
            }
            Op::ImageQueryLevels => name = "textureQueryLevels".to_string(),
            Op::ImageQuerySamples => name = if matches!(gt, GType::Image(_)) { "imageSamples" } else { "textureSamples" }.to_string(),
            Op::ImageQueryLod => {
                name = "textureQueryLod".to_string();
                args.push(self.float_ev(w[3])?);
            }
            _ => return fail("unsupported image instruction"),
        }
        let mut pre: Vec<String> = Vec::new();
        let mut r: Option<EV>;
        let mut rcode: Option<EV> = None;
        // (The state record of the element a pooled lookup reads is that many after the array's first.)
        self.tr.pool_layer = pool.clone();
        if sparse {
            let mut cs = name.chars();
            let first = cs.next().map(|c| c.to_uppercase().collect::<String>()).unwrap_or_default();
            let rest = cs.as_str();
            let rest = rest.strip_suffix("ARB").unwrap_or(rest);
            let sn = format!("sparse{first}{rest}ARB");
            let parts = sparse_lookup_parts(&mut self.tr, &sn, &args, 0, &mut pre, None).map_err(|e| wrap_err(&name, e))?;
            match parts {
                Some(p) => {
                    r = Some(p.texel);
                    rcode = Some(p.code);
                }
                None => r = None,
            }
        } else {
            r = emit_builtin_call(&mut self.tr, &name, &args, 0, &mut pre, &[]).map_err(|e| wrap_err(&name, e))?;
        }
        self.tr.gather_lod = None;
        self.tr.pool_layer = None;
        let Some(r) = r.take() else { return fail(format!("unsupported image operation {name}")) };
        for l in &pre {
            self.emit(l);
        }
        if write {
            return Ok(());
        }
        let from_k = match &r.ty {
            GType::Scalar(s) | GType::Vector(s, _) => *s,
            _ => ScalarKind::Float,
        };
        let rn = if let GType::Vector(_, n) = &r.ty { *n as i64 } else { 1 };
        if sparse {
            // Result struct { int residency code, texel }.
            let SType::Struct { members } = self.t(rt)? else { return Err(crate::error::CompileError::internal("Cannot read properties of undefined (reading 'members')")) };
            let tt = self.t(members.get(1).copied().unwrap_or(UNDEF))?;
            let mut tc = r.code.clone();
            if !matches!(tt, SType::Vector { .. }) && rn > 1 {
                tc = format!("{tc}.x");
            }
            let head = self.wt(rt)?;
            let rc = rcode.map(|e| e.code).unwrap_or_default();
            let a = self.to_result(&rc, ScalarKind::Int, members[0])?;
            let b = match self.wide_image_format(self.type_of(img_id)?) {
                Some(formatless) => self.wide_texel(&r.code, from_k, members[1], formatless)?,
                None => self.to_result(&tc, from_k, members[1])?,
            };
            return self.def(id, rt, &format!("{head}({a}, {b})"));
        }
        // A 64-bit integer image reads its value from the first two channels of the texel (and zeros and a one past them).
        // (A query of the image's size, levels or samples answers in plain integers.)
        let query = matches!(op, Op::ImageQuerySizeLod | Op::ImageQuerySize | Op::ImageQueryLevels | Op::ImageQuerySamples | Op::ImageQueryLod);
        if let (false, Some(formatless)) = (query, self.wide_image_format(self.type_of(img_id)?)) {
            let code = self.wide_texel(&r.code, from_k, rt, formatless)?;
            return self.def(id, rt, &code);
        }
        // Adapt the GLSL result to the SPIR-V result type.
        let rt_t = self.t(rt)?;
        let mut code = r.code.clone();
        let want = self.comp_count(rt)?;
        if !matches!(rt_t, SType::Vector { .. }) && rn > 1 {
            code = format!("{code}.x");
        } else if matches!(rt_t, SType::Vector { .. }) && want < rn {
            code = format!("{code}.{}", swz_prefix(want as usize));
        }
        let c = self.to_result(&code, from_k, rt)?;
        self.def(id, rt, &c)
    }

    /// The layer (an `i32` expression) a lookup of the image value `h` reads when it is an element of a pooled array of textures (see
    /// `TranslateFeatures::pool_textures_from`): the layer of the element its handle names, or of the first of the elements the shader
    /// picks one of at run time plus the index it picks with. None for any other image.
    fn pool_layer_of(&self, h: &HandleVal) -> R<Option<String>> {
        let Some(first) = h.handles.first().filter(|x| x.layer.is_some()) else { return Ok(None) };
        let base = first.layer.unwrap_or(0);
        // (The elements an index picks among are consecutive layers of the one texture array. An image array paired with a sampler
        // array indexed by another index has every image once for each sampler, the pair at `image * samplers + sampler`: runs of
        // `m` handles of one layer.)
        let m = h.handles.iter().take_while(|x| x.layer == first.layer).count().max(1);
        if h.handles.len() % m != 0 || !h.handles.iter().enumerate().all(|(k, x)| x.tex == first.tex && x.layer == Some(base + (k / m) as u32)) {
            return fail("an element of a pooled array of textures picked among others that are not consecutive layers of the array");
        }
        Ok(Some(match &h.dyn_ {
            Some(d) if h.handles.len() > m && m > 1 => format!("({base}i + i32({d}) / {m}i)"),
            Some(d) if h.handles.len() > m => format!("({base}i + i32({d}))"),
            _ => format!("{base}i"),
        }))
    }

    /// The texel `code` (of scalar kind `from_k`, in the first two channels) of a 64-bit integer image as a value of the type `ty`: a
    /// 64-bit integer or a vector of them, the channels past the first reading zero, zero and one. (An image without a format has
    /// the alpha its view's format gives the texel: a null descriptor has no format, and reads zero there.)
    fn wide_texel(&mut self, code: &str, from_k: ScalarKind, ty: u32, formatless: bool) -> R<String> {
        let want = self.comp_count(ty)? as usize;
        let code = if formatless && want == 4 {
            let tmp = self.tr.fresh("wide");
            self.emit(&format!("let {tmp} = {code};"));
            tmp
        } else {
            code.to_string()
        };
        let lo = if from_k == ScalarKind::Int { format!("bitcast<vec2<u32>>(({code}).xy)") } else { format!("({code}).xy") };
        if want == 1 {
            return Ok(lo);
        }
        let alpha = match (formatless, from_k) {
            (false, _) => "vec2<u32>(1u, 0u)".to_string(),
            (true, ScalarKind::Int) => format!("vec2<u32>(bitcast<u32>(({code}).w), 0u)"),
            (true, _) => format!("vec2<u32>(({code}).w, 0u)"),
        };
        let parts = [lo.as_str(), "vec2<u32>(0u, 0u)", "vec2<u32>(0u, 0u)", alpha.as_str()];
        Ok(format!("array<vec2<u32>, {want}>({})", parts[..want.min(4)].join(", ")))
    }

    /// `OpColorAttachmentReadEXT`, `OpDepthAttachmentReadEXT` and `OpStencilAttachmentReadEXT` (VK_EXT_shader_tile_image): the texel of
    /// the attachment at the fragment's own pixel, read from the copy of the attachment the draw takes before it (a `texture_2d_array`
    /// with a layer for each sample, see `TileRead`). Without a sample operand it is the sample the invocation shades.
    pub(crate) fn emit_tile_read(&mut self, ins: &Instruction) -> R<()> {
        use crate::spirv::spirv::BuiltIn;
        use crate::translator::{tile_var, TileRead, TileTarget};
        use crate::types::SampledKind;
        let w = &ins.w;
        let (rt, id) = (w[0], w[1]);
        let sample_at = if ins.op == Op::ColorAttachmentReadEXT { 3 } else { 2 };
        // The textures the read can be of (an array of images indexed at run time reads one of several), and the index.
        let (textures, dyn_index, sampled) = match ins.op {
            Op::ColorAttachmentReadEXT => {
                let h = self.handle_of(w[2])?;
                let GType::Sampler(sg) = &h.gt else { return fail("a tile image read of something that is not a tile image") };
                (h.handles.iter().map(|x| x.tex.clone()).collect::<Vec<_>>(), h.dyn_.clone(), sg.s)
            }
            op => {
                let (target, sampled) = if op == Op::DepthAttachmentReadEXT { (TileTarget::Depth, SampledKind::Float) } else { (TileTarget::Stencil, SampledKind::Uint) };
                let var = tile_var(target);
                if !self.tile_reads.iter().any(|t| t.target == target) {
                    self.tile_reads.push(TileRead { target, var: var.clone(), sampled });
                }
                (vec![var], None, sampled)
            }
        };
        let fc = self.builtin_ptr(BuiltIn::FragCoord as i64, true, rt)?;
        let pos = format!("vec2<i32>({}.xy)", fc.ref_);
        let sample = match w.get(sample_at) {
            Some(&s) => self.int_ev(s)?.code,
            None => self.builtin_ptr(BuiltIn::SampleId as i64, true, rt)?.ref_,
        };
        let (scalar, from) = match sampled {
            SampledKind::Float => ("f32", ScalarKind::Float),
            SampledKind::Int => ("i32", ScalarKind::Int),
            SampledKind::Uint => ("u32", ScalarKind::Uint),
        };
        let load = |tex: &str| {
            let layer = format!("clamp({sample}, 0i, i32(textureNumLayers({tex})) - 1i)");
            match ins.op {
                // (A float depth image that holds depths beyond 0 to 1 stores `(depth - lo) / width`: the draw's `depth_store` is
                // `(lo, 1 / width)` and `frag & 4` says the image is stored that way.)
                Op::DepthAttachmentReadEXT => {
                    let stored = format!("textureLoad({tex}, {pos}, {layer}, 0i)");
                    format!("select({stored}, {stored} / vk_state.depth_store.y + vk_state.depth_store.x, (vk_state.frag & 4u) != 0u)")
                }
                Op::StencilAttachmentReadEXT => format!("textureLoad({tex}, {pos}, {layer}, 0i).x"),
                _ => format!("textureLoad({tex}, {pos}, {layer}, 0i)"),
            }
        };
        let code = match (&dyn_index, textures.len()) {
            (_, 1) | (None, _) => load(&textures[0]),
            (Some(index), n) => {
                // (An array of tile images indexed at run time: one of its textures is read.)
                let value = format!("tile{id}");
                let wt = if ins.op == Op::ColorAttachmentReadEXT { format!("vec4<{scalar}>") } else { scalar.to_string() };
                self.emit(&format!("var {value}: {wt};"));
                for (k, tex) in textures.iter().enumerate().take(n) {
                    self.emit(&format!("{}if (i32({index}) == {k}i) {{ {value} = {}; }}", if k > 0 { "else " } else { "" }, load(tex)));
                }
                value
            }
        };
        if ins.op == Op::ColorAttachmentReadEXT {
            // (Adapted to the SPIR-V result type as an image read is.)
            let want = self.comp_count(rt)?;
            let code = if want < 4 && matches!(self.t(rt)?, SType::Vector { .. }) { format!("{code}.{}", swz_prefix(want as usize)) } else { code };
            let c = self.to_result(&code, from, rt)?;
            return self.def(id, rt, &c);
        }
        let c = self.to_result(&code, from, rt)?;
        self.def(id, rt, &c)
    }
}
