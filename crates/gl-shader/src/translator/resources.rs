//! Translator: buffered images, sampler state, bindless handles, dynamically indexed blocks. Ports
//! `src/glsl/translator/resources.ts`.
#![allow(dead_code)]

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::LazyLock;

use regex::Regex;

use crate::ast::{Expr, ExprKind, ExternalDecl, Stmt};
use crate::error::{CompileError, Result};
use crate::image_codec::StorageCaps;
use crate::types::{
    bindless_stage_unit_base, is_handle_type, type_name, unhandle, vec, GType, SampledKind, SamplerOrImage, SamplerType, ScalarKind,
};

use super::ast_walk::{expr_key, map_expr, map_stmt_exprs, walk_block, walk_expr};
use super::base::{BindlessTable, Translator};
use super::stage_types::{BlockKind, DefaultUniformDecl, ImageAccessKind, ImageResource, ImageResourceRef, SamplerResource, ShaderStage};
use super::symbols::{Handle, Storage, Sym, VarSym, EV};
use super::util::{sanitize, texture_wgsl_type};

/// `bindlessSlots` kind (TS `'sampler' | 'image'`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindlessKind {
    Sampler,
    Image,
}

static RE_SAMPLER_TYPE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[iu]?sampler(1D|2D|3D|Cube|2DRect|Buffer|2DMS)(Array)?(Shadow)?$").unwrap());

impl Translator {
    /// Multisample (size-only) image resource for a WGSL variable, if any.
    pub(crate) fn size_only_image(&self, v: &str) -> Option<ImageResourceRef> {
        self.images.iter().find(|i| {
            let i = i.borrow();
            i.wgsl_var == v && i.size_only
        }).cloned()
    }

    /// interpolateAt*: the interpolant (WGSL code of an input, or of an element / member of one) at the pixel
    /// center. Centroid / sample-qualified inputs hold their value at the centroid / sample, so their center
    /// value is kept in a shadow variable (InterfaceVar.centerShadow).
    pub(crate) fn interpolant_at_center(&mut self, code: &str) -> Result<String> {
        let iv = self.inputs.iter().find(|v| {
            let v = v.borrow();
            v.sampling.as_deref().is_some_and(|s| !s.is_empty())
                && (code == v.accessor || code.starts_with(&format!("{}[", v.accessor)) || code.starts_with(&format!("{}.", v.accessor)))
        });
        let Some(iv) = iv.cloned() else { return Ok(code.to_string()) };
        let (shadow, accessor) = {
            let b = iv.borrow();
            (b.center_shadow.clone().filter(|s| !s.is_empty()), b.accessor.clone())
        };
        let shadow = match shadow {
            Some(s) => s,
            None => {
                let s = format!("_wctr_{}", sanitize(&accessor));
                iv.borrow_mut().center_shadow = Some(s.clone());
                let ty = iv.borrow().ty.clone();
                let wt = self.wgsl_type(&ty)?;
                self.globals.push(format!("var<private> {s}: {wt};"));
                s
            }
        };
        Ok(format!("{shadow}{}", code.get(accessor.len()..).unwrap_or("")))
    }

    pub(crate) fn use_default_block(&mut self) {
        self.uses_default_block = true;
    }

    pub(crate) fn note_sparse_texture(&mut self, tex: &str) {
        self.sparse_tex_vars.insert(tex.to_string());
    }

    /// Whether memory barriers order coherent buffer member accesses (LayoutEmitter.fence).
    pub(crate) fn coherent_fenced(&self) -> bool {
        self.layout.fence
    }

    /// Whether the stage declares buffer-backed images (see memoryFenceDecls).
    pub(crate) fn has_buffered_images(&self) -> bool {
        self.images.iter().any(|i| i.borrow().buffered)
    }

    /// Storage texture capabilities of the device (texture-formats-tier1 / tier2).
    pub(crate) fn storage_caps(&self) -> StorageCaps {
        StorageCaps { tier1: self.opts.features.storage_tier1, tier2: self.opts.features.storage_tier2 }
    }

    /// Buffer-backed (atomic) image resource for a WGSL variable, if any.
    pub(crate) fn buffered_image(&mut self, v: &str) -> Option<ImageResourceRef> {
        let r = self.images.iter().find(|i| {
            let i = i.borrow();
            i.wgsl_var == v && i.buffered
        }).cloned();
        if r.is_some() {
            self.uses_default_block = true;
        }
        r
    }

    /// Expression for the emulated sampler state of a global sampler (None for sampler function parameters).
    pub(crate) fn sampler_state(&mut self, tex: &str) -> Option<String> {
        if self.plain_lookup || !self.samplers.iter().any(|s| s.tex_var == tex) {
            return None;
        }
        // A Vulkan-environment sampler is an object of its own: its wrapping, border color and the view's swizzle
        // are records in the engine's state buffer (`vk_state.smp`), which the emulated sampling helpers read like
        // OpenGL's records in the default block. The embedder replaces the marker with the record's index.
        if self.opts.spirv_env == super::stage_types::SpirvEnv::Vulkan {
            return Some(match self.samplers.iter().find(|s| s.tex_var == tex) {
                Some(own) if !self.lookup_smp.is_empty() && self.lookup_smp != own.smp_var => format!("vk_state.smp[{}]", self.smp_record(&format!("{tex}|{}", self.lookup_smp))),
                _ => format!("vk_state.smp[{}]", self.smp_record(tex)),
            });
        }
        self.uses_default_block = true;
        Some(format!("_u._w_smp[0u/*@smp:{tex}*/]"))
    }

    /// [`Self::sampler_state`] of the lookup `tex` makes with the sampler `smp`: a Vulkan texture sampled with a sampler of
    /// its own (a separate image and sampler paired by `OpSampledImage`) names the pair, which the embedder gives a record
    /// when the texture is sampled with several samplers.
    pub(crate) fn sampler_pair_state(&mut self, tex: &str, smp: &str) -> Option<String> {
        if self.plain_lookup {
            return None;
        }
        let own = self.samplers.iter().find(|s| s.tex_var == tex).map(|s| s.smp_var.clone())?;
        if self.opts.spirv_env == super::stage_types::SpirvEnv::Vulkan && !smp.is_empty() && smp != own {
            return Some(format!("vk_state.smp[{}]", self.smp_record(&format!("{tex}|{smp}"))));
        }
        self.sampler_state(tex)
    }

    /// The index of the state record the marker `target` (`<texture>` or `<texture>|<sampler>`) names, for `vk_state.smp[...]`: the
    /// embedder replaces the marker with the record's number. A lookup of an element of a pooled array of textures reads the record
    /// of the element, which comes `pool_layer` records after the array's first (the one the marker finds).
    pub(crate) fn smp_record(&self, target: &str) -> String {
        match &self.pool_layer {
            Some(layer) => format!("0u/*@smp:{target}*/ + u32({layer})"),
            None => format!("0u/*@smp:{target}*/"),
        }
    }

    /// Whether the SPIR-V being translated is a Vulkan module (not OpenGL's ARB_gl_spirv).
    pub(crate) fn vulkan_env(&self) -> bool {
        self.opts.spirv_env == super::stage_types::SpirvEnv::Vulkan
    }

    /// Vulkan robustImageAccess2: loads outside an image (or of a null one) return zeros, stores and atomics there do
    /// nothing.
    pub(crate) fn robust_images(&self) -> bool {
        self.vulkan_env() && self.opts.features.robust_images
    }

    /// Vulkan samplers may reduce the filtered texels to their minimum or maximum (see `TranslateFeatures::filter_minmax`).
    pub(crate) fn filter_minmax(&self) -> bool {
        self.vulkan_env() && self.opts.features.filter_minmax
    }

    /// Vulkan samplers may filter cubically (see `TranslateFeatures::filter_cubic`).
    pub(crate) fn filter_cubic(&self) -> bool {
        self.vulkan_env() && self.opts.features.filter_cubic
    }

    pub(crate) fn handle_type(&self, t: &SamplerType) -> Result<String> {
        texture_wgsl_type(t)
    }

    /// The uvec2 handle value of a sampler / image expression: a bindless value as is; a bound (texture unit) sampler as
    /// the unit (lo = unit, hi = 0: a bindless lookup of such a value uses the unit's texture), read from its sampler
    /// state record (l.z, see updateSamplerStates). Bound images have no value (0).
    pub(crate) fn handle_value(&mut self, ev: &EV, line: i64) -> Result<String> {
        if is_handle_type(&ev.ty) {
            return Ok(self.value(ev)?.code);
        }
        let h = ev.handles.as_ref().and_then(|h| h.first()).cloned();
        let Some(h) = h else {
            return self.fail(line, "the handle of a dynamically indexed sampler array element is not supported");
        };
        if ev.dyn_index.is_some() {
            return self.fail(line, "the handle of a dynamically indexed sampler array element is not supported");
        }
        if matches!(ev.ty, GType::Sampler(_)) {
            let st = self.sampler_state(&h.tex);
            return Ok(match st {
                Some(st) => format!("vec2<u32>(bitcast<u32>({st}.l.z), 0u)"),
                None => "vec2<u32>(0u)".to_string(),
            });
        }
        Ok("vec2<u32>(0u)".to_string())
    }

    /// ARB_bindless_texture: a sampler / image built-in called with a handle value: dispatched over the stage's table of
    /// the type (`emit` generates the call for one slot's static resources). The table: BINDLESS_SLOTS hidden samplers /
    /// images on virtual units the context fills per draw from the resident handles, and the hidden uniform
    /// `_wblh_<type>` with the handle value of each slot.
    pub(crate) fn bindless_call(
        &mut self,
        args: &[EV],
        line: i64,
        pre: &mut Vec<String>,
        emit: &mut dyn FnMut(&mut Translator, &[EV], &mut Vec<String>) -> Result<Option<EV>>,
    ) -> Result<Option<EV>> {
        let Some(st) = SamplerOrImage::from_gtype(&args[0].ty) else {
            return Err(CompileError::internal("bindless call without a sampler / image handle"));
        };
        let key = type_name(&unhandle(&args[0].ty));
        let tab = self.bindless_table(&st, &key, line)?;
        let v0 = self.value(&args[0])?;
        let h = self.hoist(&v0, pre, true)?;
        let mut rest: Vec<EV> = Vec::new();
        for a in &args[1..] {
            if a.lvalue || a.const_val.is_some() {
                rest.push(a.clone());
            } else {
                let v = self.value(a)?;
                rest.push(self.hoist(&v, pre, false)?);
            }
        }
        let mut results: Vec<(Option<EV>, Vec<String>)> = Vec::new();
        for (k, s) in tab.slots.iter().enumerate() {
            let mut p: Vec<String> = Vec::new();
            let mut arg0 = EV::new("", unhandle(&args[0].ty));
            arg0.handles = Some(vec![s.clone()]);
            arg0.root = Some(tab.syms[k].clone());
            arg0.simple = true;
            let mut all = vec![arg0];
            all.extend(rest.iter().cloned());
            let r = emit(self, &all, &mut p)?;
            results.push((r, p));
        }
        let Some(r0) = results.first().and_then(|r| r.0.clone()) else { return Ok(None) };
        let is_void = matches!(r0.ty, GType::Void);
        let out = if is_void { String::new() } else { self.fresh("bl") };
        if !is_void {
            let wt = self.wgsl_type(&r0.ty)?;
            pre.push(format!("var {out}: {wt};"));
        }
        // Fragment stage: lookups of handles in the table (hit) or not (miss); a draw with more handles than table slots
        // runs once per table chunk and discards the fragments that missed (linker bindlessPass).
        let frag = self.stage == ShaderStage::Fragment;
        if frag {
            self.helper("_w_blhit", "var<private> _w_blhit: bool;\nvar<private> _w_blmiss: bool;");
        }
        pre.push(format!("switch (_w_bl_slot_{key}({})) {{", h.code));
        for (k, (r, p)) in results.iter().enumerate() {
            let mut body: Vec<String> = p.clone();
            if let Some(r) = r {
                if !r.code.is_empty() {
                    body.push(if is_void { format!("{};", r.code) } else { format!("{out} = {};", r.code) });
                }
            }
            if frag {
                body.push("_w_blhit = true;".to_string());
            }
            pre.push(format!("  case {k}: {{ {} }}", body.join(" ")));
        }
        pre.push(if frag { "  default: { _w_blmiss = true; }" } else { "  default: {}" }.to_string());
        pre.push("}".to_string());
        Ok(Some(if is_void { EV::new("", r0.ty) } else { EV::new(out, r0.ty) }))
    }

    /// Slots per bindless type table: the stage's 16 sampler bindings shared by the sampler types it names.
    pub(crate) fn bindless_slots(&self, kind: BindlessKind) -> i64 {
        if kind == BindlessKind::Image {
            return 4;
        }
        let types = self.source_idents.as_ref().map_or(0, |s| s.iter().filter(|n| RE_SAMPLER_TYPE.is_match(n)).count()) as i64;
        // (Minus the bound samplers declared before the first bindless lookup.)
        let free = 16 - self.samplers.iter().filter(|x| !x.gl_name.starts_with("_wbl_")).count() as i64;
        1.max(16.min(free.div_euclid(1.max(types))))
    }

    pub(crate) fn bindless_table(&mut self, st: &SamplerOrImage, key: &str, line: i64) -> Result<BindlessTable> {
        if let Some(tab) = self.bindless_tables.get(key) {
            return Ok(tab.clone());
        }
        let t_ty = match st {
            SamplerOrImage::Sampler(s) => GType::Sampler(SamplerType { bh: false, ..*s }),
            SamplerOrImage::Image(i) => GType::Image(crate::types::ImageType { bh: false, ..*i }),
        };
        let t = SamplerOrImage::from_gtype(&t_ty).ok_or_else(|| CompileError::internal("bindless table of a non-opaque type"))?;
        let n = self.bindless_slots(if matches!(t, SamplerOrImage::Sampler(_)) { BindlessKind::Sampler } else { BindlessKind::Image });
        let unit_base = bindless_stage_unit_base(&t, self.stage.as_str());
        let mut tab = BindlessTable { slots: Vec::new(), syms: Vec::new() };
        for k in 0..n {
            let name = format!("_wbl_{}_{}_{}", self.stage.as_str(), key, k);
            let mut sym = VarSym::new(name.clone(), t_ty.clone(), Storage::Handle, "");
            sym.readonly = true;
            match &t {
                SamplerOrImage::Sampler(s) => {
                    let tex_var = self.fresh(&format!("bl{k}_tex"));
                    let smp_var = self.fresh(&format!("bl{k}_smp"));
                    self.samplers.push(SamplerResource { gl_name: name, ty: *s, tex_var: tex_var.clone(), smp_var: smp_var.clone(), binding: Some(unit_base + k) });
                    sym.handles = Some(vec![Handle { tex: tex_var, smp: smp_var, layer: None }]);
                }
                SamplerOrImage::Image(im) => {
                    // Images of any format and access: buffer-backed (image-codec.ts), the format from the virtual unit.
                    let wgsl_var = self.fresh(&format!("bl{k}_img"));
                    let format = match im.s {
                        SampledKind::Int => "r32sint",
                        SampledKind::Uint => "r32uint",
                        SampledKind::Float => "r32float",
                    };
                    let res = Rc::new(RefCell::new(ImageResource {
                        gl_name: name,
                        ty: *im,
                        wgsl_var: wgsl_var.clone(),
                        format: format.to_string(),
                        access: ImageAccessKind::ReadWrite,
                        binding: Some(unit_base + k),
                        buffered: true,
                        size_only: false,
                        formatless: true,
                    }));
                    self.images.push(res.clone());
                    sym.image = Some(vec![res]);
                    sym.handles = Some(vec![Handle { tex: wgsl_var, smp: String::new(), layer: None }]);
                }
            }
            if let Some(h) = sym.handles.as_ref().and_then(|h| h.first()) {
                tab.slots.push(h.clone());
            }
            tab.syms.push(sym.into_ref());
        }
        // The handle value of each slot (vec4: xy) in a hidden uniform, and the slot lookup.
        let uname = format!("_wblh_{}_{}", self.stage.as_str(), key);
        let ut = GType::array(vec(ScalarKind::Uint, 4), n);
        let member = self.names.borrow_mut().ident(&uname);
        self.default_uniforms.push(Rc::new(RefCell::new(DefaultUniformDecl {
            name: uname.clone(),
            ty: ut,
            member: member.clone(),
            location: None,
            binding: None,
            builtin: true,
            hidden: false,
            precision: None,
            storage_type: None,
            use_: None,
            init: None,
        })));
        self.hidden_uniforms.insert(uname);
        self.uses_default_block = true;
        self.helper(
            &format!("_w_bl_slot_{key}"),
            &format!(
                "fn _w_bl_slot_{key}(h: vec2<u32>) -> i32 {{\n  for (var k = 0u; k < {n}u; k++) {{ if (all(_u.{member}[k].xy == h)) {{ return i32(k); }} }}\n  return -1i;\n}}"
            ),
        );
        let _ = line;
        self.bindless_tables.insert(key.to_string(), tab.clone());
        Ok(tab)
    }

    pub(crate) fn zero_value(&mut self, t: &GType) -> Result<String> {
        Ok(format!("{}()", self.wgsl_type(t)?))
    }

    // ---------------------------------------------------------------------------
    // Statements

    /// Find an index into a uniform/storage block array that is not a constant expression. Each block
    /// array element is a separate WGSL variable, so such statements are expanded into a switch over
    /// the elements (see stmt()). (`&mut self`: the TS evaluates the index with `expr`; the stub says `&self`.)
    pub(crate) fn find_dyn_block_index(&mut self, e: Option<&Expr>) -> Option<Expr> {
        let mut found: Option<Expr> = None;
        walk_expr(e, &mut |x: &Expr| {
            if found.is_some() {
                return;
            }
            let ExprKind::Index { base, index } = &x.kind else { return };
            let ExprKind::Ident(bname) = &base.kind else { return };
            let Some(Sym::Var(sym)) = self.lookup(bname) else { return };
            {
                let s = sym.borrow();
                if s.storage != Storage::Block || !matches!(s.ty, GType::Array(..)) {
                    return;
                }
            }
            if matches!(index.kind, ExprKind::IntLit { .. }) {
                return;
            }
            match self.expr(index, &mut Vec::new(), false) {
                Ok(ev) => {
                    if ev.const_val.is_some() {
                        return;
                    }
                }
                Err(_) => return,
            }
            found = Some(x.clone());
        });
        found
    }

    /// Size of an implicitly sized block member array: one more than the largest constant index used
    /// (0 when it is indexed dynamically or not at all).
    pub(crate) fn implicit_array_size(&self, member: &str, instance: &str) -> i64 {
        let mut max: i64 = -1;
        let mut dynamic = false;
        // `instance.member[i]`, or `instance[k]...[l].member[i]` for arrays of blocks.
        fn inst(x: &Expr, instance: &str) -> bool {
            match &x.kind {
                ExprKind::Ident(n) => n == instance,
                ExprKind::Index { base, .. } => inst(base, instance),
                _ => false,
            }
        }
        let mut visit = |e: Option<&Expr>| {
            walk_expr(e, &mut |x: &Expr| {
                let ExprKind::Index { base: b, index } = &x.kind else { return };
                let hit = if !instance.is_empty() {
                    matches!(&b.kind, ExprKind::Member { base, name } if name == member && inst(base, instance))
                } else {
                    matches!(&b.kind, ExprKind::Ident(n) if n == member)
                };
                if !hit {
                    return;
                }
                if let ExprKind::IntLit { value, .. } = &index.kind {
                    max = max.max(*value);
                } else {
                    dynamic = true;
                }
            })
        };
        if let Some(unit) = &self.unit {
            for d in &unit.decls {
                if let ExternalDecl::Function(f) = d {
                    if let Some(body) = &f.body {
                        walk_block(body, &mut visit);
                    }
                }
            }
        }
        if dynamic {
            -1
        } else {
            max + 1
        }
    }

    pub(crate) fn is_block_array(&self, name: &str, n: i64) -> bool {
        match self.lookup(name) {
            Some(Sym::Var(v)) => {
                let v = v.borrow();
                v.storage == Storage::Block && matches!(&v.ty, GType::Array(_, len) if *len == n)
            }
            _ => false,
        }
    }

    /// Expand a statement with a dynamic block array index into a switch over the array elements.
    pub(crate) fn dyn_block_stmt(&mut self, s: &Stmt, exprs: &[Option<&Expr>], out: &mut Vec<String>) -> Result<bool> {
        let mut idx: Option<Expr> = None;
        for e in exprs {
            if idx.is_none() {
                idx = self.find_dyn_block_index(*e);
            }
        }
        let Some(idx) = idx else { return Ok(false) };
        let ExprKind::Index { base: idx_base, index: idx_index } = &idx.kind else { return Ok(false) };
        let ExprKind::Ident(base_name) = &idx_base.kind else { return Ok(false) };
        let Some(Sym::Var(sym)) = self.lookup(base_name) else {
            return Err(CompileError::internal("dynamic block index of a non-variable"));
        };
        // Uniform block arrays take constant indices before GLSL 4.00 / ARB_gpu_shader5 (GLSL 1.50 section 4.3.7).
        let is_ubo = sym.borrow().block_array.as_ref().and_then(|a| a.first()).is_some_and(|b| b.borrow().kind == BlockKind::Ubo);
        if is_ubo && self.es_version == 0 && self.version < 400 && !self.extension_enabled("GL_ARB_gpu_shader5") {
            return self.fail(idx.line, "uniform block arrays must be indexed with constant expressions before GLSL 4.00");
        }
        // ESSL 3.00 / 3.10: uniform and shader storage block arrays take constant integral indices (ESSL 3.20 or
        // EXT/OES_gpu_shader5 allow dynamically uniform ones).
        if self.es_version != 0
            && self.es_version < 320
            && !self.es_ext_enabled.contains("GL_EXT_gpu_shader5")
            && !self.es_ext_enabled.contains("GL_OES_gpu_shader5")
        {
            return self.fail(idx.line, "block arrays must be indexed with constant integral expressions in ESSL 3.00 / 3.10");
        }
        let n = match &sym.borrow().ty {
            GType::Array(_, n) => *n,
            _ => 0,
        };
        let mut pre: Vec<String> = Vec::new();
        let ev = self.expr(idx_index, &mut pre, false)?;
        let sel = self.value(&ev)?;
        if !matches!(sel.ty, GType::Scalar(ScalarKind::Int | ScalarKind::Uint)) {
            return self.fail(idx.line, "array index must be an integer");
        }
        out.extend(pre);
        let t = self.fresh("bi");
        out.push(format!("let {t} = i32({});", sel.code));
        // Identical side-effect free index expressions select the same element.
        let key = if super::ast_walk::expr_has_effects(idx_index) { None } else { Some(expr_key(idx_index)) };
        let target_id = idx.id;
        let mut cases: Vec<String> = Vec::new();
        for k in 0..n {
            let lit = Expr::new(idx.line, ExprKind::IntLit { value: k, unsigned: false, big: None });
            let mut rewrite = |e: &Expr| -> Expr {
                map_expr(e, &mut |x: &Expr| {
                    if x.id == target_id {
                        if let ExprKind::Index { base, .. } = &x.kind {
                            return Some(Expr::new(x.line, ExprKind::Index { base: base.clone(), index: Box::new(lit.clone()) }));
                        }
                    }
                    if let Some(key) = &key {
                        if let ExprKind::Index { base, index } = &x.kind {
                            if let ExprKind::Ident(bn) = &base.kind {
                                if self.is_block_array(bn, n) && &expr_key(index) == key {
                                    return Some(Expr::new(x.line, ExprKind::Index { base: base.clone(), index: Box::new(lit.clone()) }));
                                }
                            }
                        }
                    }
                    None
                })
            };
            let mapped = map_stmt_exprs(s, &mut rewrite);
            let mut body: Vec<String> = Vec::new();
            self.stmt(&mapped, &mut body)?;
            cases.push(format!("  case {k}i: {{"));
            cases.extend(body.iter().map(|l| format!("    {l}")));
            cases.push("  }".to_string());
        }
        out.push(format!("switch ({t}) {{"));
        out.extend(cases);
        out.push("  default: {}".to_string());
        out.push("}".to_string());
        Ok(true)
    }
}
