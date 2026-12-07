//! Translator: interface variables, default-block uniforms, opaque types. Ports `src/glsl/translator/interfaces.ts`
//! (the uniform / buffer / IO blocks, `blockDecl` and `interfaceBlock`, are in `interfaces_blocks.rs`).
#![allow(dead_code)]

use std::cell::RefCell;
use std::rc::Rc;

use indexmap::IndexMap;

use crate::ast::{Declarator, Qualifiers};
use crate::consteval::{ConstScalar, ConstVal};
use crate::error::Result;
use crate::image_codec::{native_image_access, ImageAccess};
use crate::layout::{Layout, MemRep};
use crate::types::{
    contains_double, contains_half, contains_opaque, half_to_float, handle_storage, has_handle, is_handle_type, is_opaque, type_name,
    unhandle, GType, ScalarKind, UINT,
};

use super::base::Translator;
use super::base_types::BindlessMode;
use super::extensions::BindingKind;
use super::stage_types::{
    AtomicCounterDecl, AtomicCounterResource, DefaultUniformDecl, ImageAccessKind, ImageResource, InterfaceVar, SamplerResource,
    ShaderStage, MAX_PATCH_VERTICES,
};
use super::symbols::{Dir, Handle, Storage, Sym, VarSym, VarSymRef};
use super::util::{array_element_count, array_leaf, image_format, leaf_scalar, sanitize, MAX_RESOURCE_ELEMENTS};

/// `glName.split(/[.[]/)[0]`.
fn base_name(gl_name: &str) -> &str {
    gl_name.split(['.', '[']).next().unwrap_or("")
}

impl Translator {
    pub(crate) fn interface_var(&mut self, dir: Dir, q: &Qualifiers, decl: &Declarator, t: &GType) -> Result<()> {
        let mut t = t.clone();
        let stage = self.stage;
        if stage == ShaderStage::Compute {
            return self.fail(decl.line, format!("compute shaders cannot declare '{}' variables", dir.as_str()));
        }
        if contains_opaque(&t) {
            return self.fail(decl.line, "opaque types cannot be shader inputs/outputs");
        }
        if has_handle(&t) && stage == ShaderStage::Fragment && dir == Dir::Out {
            return self.fail(decl.line, "samplers and images cannot be fragment shader outputs");
        }
        // GLSL 1.10-1.40 §4.3.6: varyings (and in/out variables before 1.50) cannot be structures.
        if self.es_version == 0 && self.version < 150 && matches!(array_leaf(&t), GType::Struct(_)) {
            return self.fail(decl.line, format!("'{}': structures cannot be shader inputs/outputs before GLSL 1.50", decl.name));
        }
        if leaf_scalar(&t) == Some(ScalarKind::Bool) {
            return self.fail(decl.line, "bool shader inputs/outputs are not allowed");
        }
        self.check_flat(dir, q.interpolation, &t, &decl.name, decl.line)?;
        let has_loc = self.has_layout(q, "location");
        self.check_component(q, &t, has_loc, decl.line)?;
        let mut xfb_at: Option<(i64, i64)> = None;
        if q.layout.iter().any(|l| l.name.starts_with("xfb_")) {
            if dir != Dir::Out {
                return self.fail(decl.line, "transform feedback layout qualifiers only apply to outputs");
            }
            let b = self.xfb_buffer_of(q, decl.line, None)?;
            self.xfb_stride(b, q, decl.line)?;
            if let Some(off) = self.layout_value(q, "xfb_offset")?.value() {
                self.xfb_capture(b, off, &t, &decl.name, decl.line)?;
                xfb_at = Some((b, off));
            }
        }
        if stage == ShaderStage::Fragment && dir == Dir::Out && contains_double(&t) {
            return self.fail(decl.line, "fragment shader outputs cannot be double");
        }
        let code = self.names.borrow_mut().ident(&decl.name);
        if let Some((buffer, offset)) = xfb_at {
            let stream = if stage == ShaderStage::Geometry { self.out_stream(&[Some(q)])? } else { 0 };
            self.xfb_decls.push(super::stage_types::XfbDecl { name: decl.name.clone(), acc: code.clone(), ty: t.clone(), buffer, offset, stream });
        }
        let loc = self.layout_value(q, "location")?.value();
        let index = self.layout_value(q, "index")?.value();
        if index.is_some() {
            self.require_es_extension(&["GL_EXT_blend_func_extended"], "layout(index)", decl.line)?;
        }
        if let (Some(index), true) = (index, self.es_version == 0) {
            if stage != ShaderStage::Fragment || dir != Dir::Out {
                return self.fail(decl.line, "layout(index) can only qualify fragment shader outputs");
            }
            if loc.is_none() {
                return self.fail(decl.line, "layout(index) requires layout(location)");
            }
            if !(0..=1).contains(&index) {
                return self.fail(decl.line, format!("layout(index = {index}) must be 0 or 1"));
            }
        }
        if loc.is_some()
            && self.es_version == 0
            && self.version < 330
            && !self.extension_enabled("GL_ARB_explicit_attrib_location")
            && !self.extension_enabled("GL_ARB_separate_shader_objects")
        {
            return self.fail(decl.line, "layout(location) on shader inputs and outputs requires GLSL 3.30 or GL_ARB_explicit_attrib_location");
        }
        // ARB_explicit_attrib_location: locations on vertex inputs and fragment outputs only; other interfaces need
        // GLSL 4.10 or ARB_separate_shader_objects.
        if loc.is_some()
            && self.es_version == 0
            && self.version < 410
            && !self.extension_enabled("GL_ARB_separate_shader_objects")
            && ((stage == ShaderStage::Vertex && dir == Dir::Out) || (stage == ShaderStage::Fragment && dir == Dir::In))
        {
            return self.fail(
                decl.line,
                format!(
                    "layout(location) cannot qualify {} shader {} before GLSL 4.10 (or GL_ARB_separate_shader_objects)",
                    stage.as_str(),
                    if dir == Dir::In { "inputs" } else { "outputs" }
                ),
            );
        }
        for l in ["origin_upper_left", "pixel_center_integer"] {
            if self.has_layout(q, l) {
                return self.fail(decl.line, format!("layout({l}) can only qualify gl_FragCoord"));
            }
        }
        let mut per_vertex = false;
        let mut space = "private";
        let is_patch = q.patch;
        if stage == ShaderStage::Vertex && dir == Dir::In {
            // Double vertex inputs: GLSL 4.10 / GL_ARB_vertex_attrib_64bit.
            if contains_double(&t) && self.es_version == 0 && self.version < 410 && !self.extension_enabled("GL_ARB_vertex_attrib_64bit") {
                return self.fail(decl.line, "double vertex shader inputs require GLSL 4.10 or GL_ARB_vertex_attrib_64bit");
            }
            if q.centroid || q.sample || is_patch {
                return self.fail(
                    decl.line,
                    format!(
                        "vertex shader inputs cannot be '{}' qualified",
                        if q.centroid {
                            "centroid"
                        } else if q.sample {
                            "sample"
                        } else {
                            "patch"
                        }
                    ),
                );
            }
            let leaf = if let GType::Array(of, _) = &t { (**of).clone() } else { t.clone() };
            if matches!(leaf, GType::Struct(_)) {
                return self.fail(decl.line, "vertex shader inputs cannot be structures");
            }
            if matches!(t, GType::Array(..)) && self.es_version == 0 && self.version < 150 {
                return self.fail(decl.line, "vertex shader inputs cannot be arrays before GLSL 1.50");
            }
        }
        if is_patch
            && !((stage == ShaderStage::TessControl && dir == Dir::Out) || (stage == ShaderStage::TessEvaluation && dir == Dir::In))
        {
            return self.fail(decl.line, "'patch' qualifier is only allowed on tessellation control outputs and tessellation evaluation inputs");
        }
        if stage == ShaderStage::Geometry && dir == Dir::In {
            let GType::Array(of, n) = &t else { return self.fail(decl.line, "geometry shader inputs must be arrays") };
            let of = of.clone();
            let n = self.gs_input_size(*n, &decl.name, decl.line)?;
            t = GType::Array(of, n);
            per_vertex = true;
        } else if (stage == ShaderStage::TessControl || (stage == ShaderStage::TessEvaluation && dir == Dir::In)) && !is_patch {
            let GType::Array(of, n) = &t else {
                return self.fail(decl.line, "per-vertex tessellation inputs/outputs must be arrays");
            };
            let (of, n) = (of.clone(), *n);
            if n >= 0
                && stage == ShaderStage::TessControl
                && dir == Dir::Out
                && self.tess.out_vertices != 0
                && n != self.tess.out_vertices
            {
                return self.fail(
                    decl.line,
                    format!(
                        "tessellation control output '{}' size {n} does not match layout(vertices = {})",
                        decl.name, self.tess.out_vertices
                    ),
                );
            }
            if dir == Dir::In {
                self.check_patch_input_size(n, &decl.name)?;
            }
            if n < 0 {
                let n2 = if stage == ShaderStage::TessControl && dir == Dir::Out { self.tess.out_vertices } else { MAX_PATCH_VERTICES };
                if n2 == 0 {
                    return self.fail(decl.line, "layout(vertices = N) out must be declared before tessellation control outputs");
                }
                t = GType::Array(of, n2);
            }
            per_vertex = true;
        }
        if stage == ShaderStage::TessControl && dir == Dir::Out {
            space = "workgroup";
        }
        let wt = self.wgsl_type(&t)?;
        self.globals.push(format!("var<{space}> {code}: {wt};"));
        // (Bindless sampler / image values cross the interface as their uvec2 handle storage.)
        let iv_type = handle_storage(&match &t {
            GType::Array(of, _) if per_vertex => (**of).clone(),
            _ => t.clone(),
        });
        let info = self.interpolation_of(q, &t)?;
        let mut iv = InterfaceVar::new(
            decl.name.clone(),
            iv_type,
            loc,
            if per_vertex { format!("{code}[$k]") } else { code.clone() },
            info.interpolation,
        );
        iv.sampling = info.sampling;
        iv.aux_qual = info.aux_qual;
        iv.index = index;
        iv.per_vertex = per_vertex;
        iv.patch = is_patch;
        if self.es_version != 0 {
            iv.precision = self.precision_of(q.precision.as_deref(), &t);
        }
        if stage == ShaderStage::Geometry && dir == Dir::Out {
            iv.stream = Some(self.out_stream(&[Some(q)])?);
        }
        if let Some(c) = self.layout_value(q, "component")?.value() {
            if c != 0 {
                iv.component = Some(c);
            }
        }
        if per_vertex {
            if let GType::Array(_, n) = &t {
                iv.vertex_count = Some(*n);
            }
        }
        if q.invariant {
            iv.invariant = true;
        }
        let iv = iv.into_ref();
        if dir == Dir::In {
            self.inputs.push(iv.clone());
        } else {
            self.outputs.push(iv.clone());
        }
        let mut sym = VarSym::new(
            decl.name.clone(),
            t.clone(),
            if dir == Dir::In { Storage::Input } else { Storage::Output },
            code.clone(),
        );
        sym.readonly = dir == Dir::In;
        sym.iface = Some(iv);
        self.declare(&decl.name, Sym::Var(sym.into_ref()), decl.line)?;
        if let Some(init) = &decl.init {
            if dir == Dir::In {
                return self.fail(decl.line, "shader inputs cannot have initializers");
            }
            if space == "workgroup" {
                return self.fail(decl.line, "tessellation control outputs cannot have initializers");
            }
            let mut pre: Vec<String> = Vec::new();
            let init = self.initializer(init, &t, &mut pre)?;
            self.prologue.extend(pre);
            self.prologue.push(format!("{code} = {};", init.code));
        }
        Ok(())
    }

    /// A default-block uniform. `precision`: TS optional ESSL precision.
    pub(crate) fn uniform_var(&mut self, q: &Qualifiers, decl: &Declarator, t: &GType, precision: Option<&str>) -> Result<()> {
        let mut t = t.clone();
        let binding = self.layout_value(q, "binding")?.value();
        let location = self.layout_value(q, "location")?.value();
        let is_atomic = matches!(t, GType::AtomicUint) || (matches!(t, GType::Array(..)) && matches!(array_leaf(&t), GType::AtomicUint));
        if is_atomic {
            // ESSL 3.10 section 4.7.4: atomic counters are highp only.
            if self.es_version != 0 {
                if let Some(p) = precision {
                    if !p.is_empty() && p != "highp" {
                        return self.fail(decl.line, format!("atomic counters cannot be declared {p}"));
                    }
                }
            }
            let Some(binding) = binding else { return self.fail(decl.line, "atomic counters require layout(binding = N)") };
            if location.is_some() {
                return self.fail(decl.line, "layout(location) is not allowed on atomic counters");
            }
            self.check_binding(Some(binding), 1, BindingKind::Atomic, decl.line)?;
            let offset = match self.layout_value(q, "offset")?.value() {
                Some(o) => o,
                None => self.atomic_next_offset.get(&binding).copied().unwrap_or(0),
            };
            if offset % 4 != 0 {
                return self.fail(decl.line, "atomic counter offsets must be multiples of 4");
            }
            if let GType::Array(_, n) = &t {
                if *n < 0 {
                    return self.fail(decl.line, "atomic counter arrays must be sized");
                }
            }
            // Arrays of arrays are flattened (consecutive counters, innermost dimension fastest).
            let array_size = if matches!(t, GType::Array(..)) { array_element_count(&t).max(1) } else { 0 };
            let end = offset + 4 * array_size.max(1);
            let max_size = self.builtin_limit("gl_MaxAtomicCounterBufferSize");
            // A counter whose own offset is out of range is a compile error (KHR-GL46 shader_atomic_counters negative-large-offset);
            // an array running past the end is reported when the program links (GLSL permits either; KHR-GL46 arrays_of_arrays
            // AtomicDeclaration leaves a shader that failed to compile attached to its next program).
            if offset + 4 > max_size {
                return self.fail(decl.line, format!("atomic counter '{}' exceeds gl_MaxAtomicCounterBufferSize ({max_size} bytes)", decl.name));
            }
            if end > max_size {
                self.link_errors.push(format!("atomic counter '{}' exceeds gl_MaxAtomicCounterBufferSize ({max_size} bytes)", decl.name));
            }
            let overlaps = self
                .atomic_counters
                .get(&binding)
                .and_then(|ac| ac.borrow().counters.clone())
                .unwrap_or_default()
                .iter()
                .any(|c| offset < c.offset + 4 * c.array_size.max(1) && c.offset < end);
            if overlaps {
                return self.fail(decl.line, format!("atomic counter '{}' overlaps another counter at binding {binding}", decl.name));
            }
            self.atomic_next_offset.insert(binding, end);
            let ac = match self.atomic_counters.get(&binding).cloned() {
                Some(ac) => ac,
                None => {
                    let wgsl_var = self.fresh(&format!("ac{binding}_"));
                    let ac = Rc::new(RefCell::new(AtomicCounterResource { binding, wgsl_var, counters: Some(Vec::new()), data_size: None }));
                    self.atomic_counters.insert(binding, ac.clone());
                    ac
                }
            };
            let mut dims: Vec<i64> = Vec::new();
            let mut x = &t;
            while let GType::Array(of, n) = x {
                dims.push(*n);
                x = of;
            }
            let wgsl_var = ac.borrow().wgsl_var.clone();
            {
                let mut a = ac.borrow_mut();
                a.counters.get_or_insert_with(Vec::new).push(AtomicCounterDecl {
                    name: decl.name.clone(),
                    offset,
                    array_size,
                    dims: if dims.len() > 1 { Some(dims) } else { None },
                });
            }
            // Represent as an index into an array<atomic<u32>>.
            // `_wacb_*`: word bias of the binding (GL counter ranges start at any multiple of 4 bytes; WebGPU binds
            // at the storage offset alignment), defined by the linker.
            let mut sym = VarSym::new(decl.name.clone(), t.clone(), Storage::Uniform, format!("{wgsl_var}[{} + _wacb_{wgsl_var}]", offset / 4));
            sym.readonly = false;
            sym.rep = Some(MemRep::Atomic(UINT));
            sym.use_keys = Some(vec![format!("uniform:{}", decl.name), format!("ac:{binding}")]);
            if let GType::Array(of, n) = &t {
                sym.code = wgsl_var.clone();
                sym.rep = Some(MemRep::Array { elem: of.clone(), n: *n, of: Rc::new(MemRep::Atomic(UINT)), wgsl: "array<atomic<u32>>".to_string() });
                sym.ac_offset = Some(offset / 4);
            }
            self.declare(&decl.name, Sym::Var(sym.into_ref()), decl.line)?;
            return Ok(());
        }
        // ARB_bindless_texture: sampler / image uniforms are bound (texture / image units, the static path) unless
        // qualified bindless_sampler / bindless_image (or that default): then values in the default block.
        let bleaf = array_leaf(&t);
        if is_handle_type(&bleaf) {
            let (kind, mode) = if matches!(bleaf, GType::Sampler(_)) { ("sampler", self.bindless_defaults.sampler) } else { ("image", self.bindless_defaults.image) };
            let bindless = self.has_layout(q, &format!("bindless_{kind}"))
                || (!self.has_layout(q, &format!("bound_{kind}")) && mode == Some(BindlessMode::Bindless));
            if decl.init.is_some() {
                return self.fail(decl.line, format!("'{}': {kind} uniforms cannot have initializers", decl.name));
            }
            if !bindless {
                t = unhandle(&t);
            }
        }
        let mut sym0 = VarSym::new(decl.name.clone(), t.clone(), Storage::Uniform, "");
        sym0.readonly = true;
        sym0.use_keys = Some(vec![format!("uniform:{}", decl.name)]);
        let sym: VarSymRef = sym0.into_ref();
        let is_array = matches!(t, GType::Array(..));
        if is_opaque(&t) || (is_array && is_opaque(&array_leaf(&t))) {
            let count = if is_array { array_element_count(&t) } else { 1 };
            let kind = if matches!(array_leaf(&t), GType::Image(_)) { BindingKind::Image } else { BindingKind::Sampler };
            self.check_binding(binding, count, kind, decl.line)?;
            if matches!(array_leaf(&t), GType::Sampler(_))
                && is_array
                && array_element_count(&t) > self.builtin_constant("gl_MaxCombinedTextureImageUnits")
            {
                return self.fail(
                    decl.line,
                    format!("'{}': {} samplers exceed gl_MaxCombinedTextureImageUnits", decl.name, array_element_count(&t)),
                );
            }
            let handles = self.declare_opaque(&decl.name, &t, q, binding, decl.line, &sym)?;
            {
                let mut s = sym.borrow_mut();
                s.handles = Some(handles);
                s.storage = Storage::Handle;
                if !q.memory.is_empty() {
                    s.memory = Some(q.memory.clone());
                }
            }
            // Opaque uniforms have locations (glUniform1i sets the unit) but no storage in the default block.
            self.default_uniforms.push(Rc::new(RefCell::new(new_default_uniform(&decl.name, &t, "", location, binding))));
        } else {
            if binding.is_some() && !contains_opaque(&t) && !is_handle_type(&array_leaf(&t)) {
                return self.fail(decl.line, "layout(binding) is only allowed on opaque uniforms and blocks");
            }
            if decl.init.is_some() && self.es_version == 0 && self.version < 120 {
                return self.fail(decl.line, "uniform initializers require GLSL 1.20");
            }
            // ESSL 3.00 section 4.3.5: uniforms are initialized only by the API (0 at link time).
            if decl.init.is_some() && self.es_version >= 300 {
                return self.fail(decl.line, format!("'{}': uniforms cannot have initializers in GLSL ES", decl.name));
            }
            if decl.init.is_some() {
                // Uniform initializers set the initial value; record it for the linker via a constant.
                self.warn(decl.line, &format!("uniform initializer for '{}' is applied at link time", decl.name));
            }
            let member = self.names.borrow_mut().ident(&decl.name);
            sym.borrow_mut().code = format!("_u.{member}");
            // Emulated half floats: stored as floats in the default block (its layout is internal; the context rounds).
            let storage = if self.half_emu() && contains_half(&t) { Some(half_to_float(&t)) } else { None };
            let rep = self.layout.rep(storage.as_ref().unwrap_or(&t), Layout::Std140, true)?;
            sym.borrow_mut().rep = Some(rep);
            if contains_opaque(&t) {
                let mut m: IndexMap<String, VarSymRef> = IndexMap::new();
                self.declare_opaque_members(&decl.name, &t, q, binding, decl.line, &mut m, "")?;
                sym.borrow_mut().opaque_members = Some(m);
            }
            let mut du = new_default_uniform(&decl.name, &t, &member, location, binding);
            du.storage_type = storage;
            if let Some(p) = precision {
                if !p.is_empty() {
                    du.precision = Some(p.to_string());
                }
            }
            let du = Rc::new(RefCell::new(du));
            self.default_uniforms.push(du.clone());
            self.uniform_decls.insert(super::symbols::PtrKey(sym.clone()), du.clone());
            // A bindless sampler / image uniform with layout(binding): its initial value names that unit.
            if let Some(binding) = binding {
                if is_handle_type(&array_leaf(&t)) {
                    let n = if is_array { array_element_count(&t) } else { 1 };
                    let mut v: Vec<ConstScalar> = Vec::new();
                    for i in 0..n {
                        v.push(ConstScalar::Num((binding + i) as f64));
                        v.push(ConstScalar::Num(0.0));
                    }
                    du.borrow_mut().init = Some(ConstVal { ty: t.clone(), v });
                }
            }
            if let Some(dinit) = &decl.init {
                let init = self.initializer(dinit, &t, &mut Vec::new())?;
                // Arrays and structures: their constant elements, flattened in declaration order.
                let cv = match init.const_val {
                    Some(c) => Some(c),
                    None => self.flat_const_init(dinit, &t)?.map(|v| ConstVal { ty: t.clone(), v }),
                };
                if let Some(cv) = cv {
                    du.borrow_mut().init = Some(cv);
                }
            }
        }
        self.declare(&decl.name, Sym::Var(sym), decl.line)
    }

    /// Samplers/images inside uniform structs: create handle symbols keyed by member path ("lights[1].shadow" -> key ".shadow" per element).
    pub(crate) fn declare_opaque_members(
        &mut self,
        base: &str,
        t: &GType,
        q: &Qualifiers,
        binding: Option<i64>,
        line: i64,
        out: &mut IndexMap<String, VarSymRef>,
        path: &str,
    ) -> Result<()> {
        match t {
            GType::Struct(st) => {
                for f in &st.fields {
                    if !contains_opaque(&f.ty) {
                        continue;
                    }
                    let p = format!("{path}.{}", f.name);
                    if is_opaque(&f.ty) || (matches!(f.ty, GType::Array(..)) && is_opaque(&array_leaf(&f.ty))) {
                        let mut s = VarSym::new(format!("{base}{p}"), f.ty.clone(), Storage::Handle, "");
                        s.readonly = true;
                        let sym = s.into_ref();
                        let handles = self.declare_opaque(&format!("{base}{p}"), &f.ty, q, None, line, &sym)?;
                        sym.borrow_mut().handles = Some(handles);
                        out.insert(p, sym);
                    } else {
                        self.declare_opaque_members(base, &f.ty, q, binding, line, out, &p)?;
                    }
                }
            }
            GType::Array(of, n) => {
                for i in 0..*n {
                    if i >= MAX_RESOURCE_ELEMENTS || out.len() as i64 > MAX_RESOURCE_ELEMENTS {
                        return self.fail(line, format!("'{base}': too many elements (more than {MAX_RESOURCE_ELEMENTS})"));
                    }
                    self.declare_opaque_members(base, of, q, binding, line, out, &format!("{path}[{i}]"))?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn declare_opaque(
        &mut self,
        gl_name: &str,
        t: &GType,
        q: &Qualifiers,
        binding: Option<i64>,
        line: i64,
        sym: &VarSymRef,
    ) -> Result<Vec<Handle>> {
        let is_array = matches!(t, GType::Array(..));
        let leaf = if is_array { array_leaf(t) } else { t.clone() };
        let count = if is_array { array_element_count(t) } else { 1 };
        if let GType::Array(_, n) = t {
            if *n < 0 {
                return self.fail(line, "unsized sampler arrays are not supported");
            }
        }
        if count > MAX_RESOURCE_ELEMENTS {
            return self.fail(line, format!("'{gl_name}': {count} elements exceed the supported maximum ({MAX_RESOURCE_ELEMENTS})"));
        }
        let mut handles: Vec<Handle> = Vec::new();
        // Element names: `a[i]`, or `a[i][j]` for arrays of arrays (GL uniform names).
        let mut dims: Vec<i64> = Vec::new();
        let mut x = t;
        while let GType::Array(of, n) = x {
            dims.push(*n);
            x = of;
        }
        let suffix = |mut i: i64| -> String {
            let mut r = String::new();
            for d in (0..dims.len()).rev() {
                r = format!("[{}]{r}", i % dims[d]);
                i = i.div_euclid(dims[d]);
            }
            r
        };
        let base0 = base_name(gl_name).to_string();
        for i in 0..count {
            let name = if count > 1 || is_array { format!("{gl_name}{}", suffix(i)) } else { gl_name.to_string() };
            let sanitized: String = gl_name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect();
            let base = format!("{}{}", self.names.borrow_mut().ident(&sanitized), if is_array { format!("_{i}") } else { String::new() });
            match &leaf {
                GType::Sampler(s) => {
                    let tex_var = self.fresh(&format!("{}_tex", sanitize(&base)));
                    let smp_var = self.fresh(&format!("{}_smp", sanitize(&base)));
                    self.samplers.push(SamplerResource {
                        gl_name: name,
                        ty: *s,
                        tex_var: tex_var.clone(),
                        smp_var: smp_var.clone(),
                        binding: binding.map(|b| b + i),
                    });
                    handles.push(Handle { tex: tex_var, smp: smp_var, layer: None });
                }
                GType::Image(im) => {
                    let fmt = q.layout.iter().find(|l| image_format(&l.name).is_some());
                    let wgsl_var = self.fresh(&format!("{}_img", sanitize(&base)));
                    let loads = self.image_loads.contains(&base0);
                    let stores = self.image_stores.contains(&base0);
                    let mut access = if loads && stores {
                        ImageAccessKind::ReadWrite
                    } else if loads {
                        ImageAccessKind::Read
                    } else {
                        ImageAccessKind::Write
                    };
                    if q.memory.contains("readonly") {
                        access = ImageAccessKind::Read;
                    }
                    if q.memory.contains("writeonly") {
                        access = ImageAccessKind::Write;
                    }
                    if fmt.is_none() && access != ImageAccessKind::Write && !self.extension_enabled("GL_EXT_shader_image_load_formatted") {
                        return self.fail(line, format!("image '{gl_name}' requires a format layout qualifier"));
                    }
                    let format = match fmt {
                        Some(f) => image_format(&f.name).unwrap_or("rgba8unorm"),
                        None => "rgba8unorm",
                    };
                    let atomics = self.image_atomics.contains(&base0);
                    if atomics && !["r32uint", "r32sint", "r32float"].contains(&format) {
                        return self.fail(line, "image atomics require an r32ui, r32i or r32f image");
                    }
                    if atomics {
                        access = ImageAccessKind::ReadWrite;
                    }
                    // Multisample images bind the per-sample layers of their (emulated) texture; one only queried for its
                    // size / sample count needs no binding.
                    let size_only = im.ms && !loads && !stores && !atomics;
                    // Buffer-backed images (see image-codec.ts): atomics, formats / accesses WebGPU storage textures lack, and
                    // coherent / volatile images both read and written (their accesses are 32-bit atomics, visible to the other
                    // invocations of the draw).
                    let coherent = q.memory.contains("coherent") || q.memory.contains("volatile");
                    let caps = self.storage_caps();
                    let ia = match access {
                        ImageAccessKind::Read => ImageAccess::Read,
                        ImageAccessKind::Write => ImageAccess::Write,
                        ImageAccessKind::ReadWrite => ImageAccess::ReadWrite,
                    };
                    let buffered = !size_only
                        && (atomics
                            || self.opts.force_buffered_images.iter().any(|x| *x == base0)
                            || (fmt.is_some() && ((coherent && access == ImageAccessKind::ReadWrite) || !native_image_access(format, ia, caps)))
                            // Coherent images that may be bound to the same image as a buffer-backed coherent one (both share its
                            // buffer: see imageBufAliases).
                            || (fmt.is_some()
                                && coherent
                                && (loads || stores)
                                && self.buffered_coherent_image_peer(&base0, fmt.map(|f| f.name.as_str()).unwrap_or("")))
                            // Format-less writeonly images store with the unit's format: without texture-formats-tier1 many image formats
                            // have no storage texture, so they are buffer-backed (any unit format, see bufferedImageCodec).
                            || (fmt.is_none() && stores && !caps.tier1)
                            // Format-less loads (GL_EXT_shader_image_load_formatted): decoded from the unit's format.
                            || (fmt.is_none() && loads));
                    // Unused images (or only queried for their size) that cannot be storage textures: a read-only buffer binding.
                    if buffered && !loads && !stores && !atomics && !q.memory.contains("writeonly") {
                        access = ImageAccessKind::Read;
                    }
                    let res = Rc::new(RefCell::new(ImageResource {
                        gl_name: name,
                        ty: *im,
                        wgsl_var: wgsl_var.clone(),
                        format: format.to_string(),
                        access: if size_only { ImageAccessKind::Read } else { access },
                        binding: binding.map(|b| b + i),
                        buffered,
                        size_only,
                        formatless: fmt.is_none(),
                    }));
                    self.images.push(res.clone());
                    sym.borrow_mut().image.get_or_insert_with(Vec::new).push(res);
                    handles.push(Handle { tex: wgsl_var, smp: String::new(), layer: None });
                }
                _ => return self.fail(line, format!("unsupported opaque type {}", type_name(&leaf))),
            }
        }
        Ok(handles)
    }

    /// true for layout(row_major), false for layout(column_major), None if neither (last one wins).
    pub(crate) fn major_qualifier(&self, q: &Qualifiers) -> Option<bool> {
        let mut r: Option<bool> = None;
        for l in &q.layout {
            if l.name == "row_major" {
                r = Some(true);
            } else if l.name == "column_major" {
                r = Some(false);
            }
        }
        r
    }
}

/// `{ name, type, member, location, binding }` of a default uniform, every other property absent.
fn new_default_uniform(name: &str, ty: &GType, member: &str, location: Option<i64>, binding: Option<i64>) -> DefaultUniformDecl {
    DefaultUniformDecl {
        name: name.to_string(),
        ty: ty.clone(),
        member: member.to_string(),
        location,
        binding,
        builtin: false,
        hidden: false,
        precision: None,
        storage_type: None,
        use_: None,
        init: None,
    }
}
