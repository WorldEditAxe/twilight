//! `analyze`: what an entry point statically uses.

use std::collections::HashMap;

use gl_shader::linker::{io_leaves, io_slots};
use gl_shader::translator::{DescriptorEntry, DescriptorKind, InterfaceVar, TranslatedStage};
use gl_shader::types::{GType, SampledKind, SamplerDim, SamplerType, ScalarKind};

use crate::memo::{module_hash, Memo, ModuleKey, SMALL_INPUTS};
use crate::spirv::translate;
use crate::{ElementPair, HeapLengths, TileInfo, TileReadFact, Robust, ImageDim, ImageFacts, IoVar, Resource, ResourceKind, SampleKind, SamplerPair, ShaderError, ShaderInfo, Stage, StorageAccess, TessFacts, TessPrim, XfbLayout};

pub fn analyze(words: &[u32], entry_point: &str, stage: Stage) -> Result<ShaderInfo, ShaderError> {
    analyze_specialized(words, entry_point, stage, &HashMap::new())
}

/// [`analyze`] of the entry point with the specialization constants `spec` (by constant id) applied: the sizes of
/// interface arrays, the workgroup size and the like depend on them.
pub fn analyze_specialized(words: &[u32], entry_point: &str, stage: Stage, spec: &HashMap<u32, Vec<u8>>) -> Result<ShaderInfo, ShaderError> {
    analyze_heap(words, entry_point, stage, spec, HeapLengths::default())
}

/// [`analyze_specialized`] with the run-time sized arrays of descriptors that the shader reaches through the heaps by itself as
/// long as `heap_lengths` says (see [`Robust::heap_lengths`]).
pub fn analyze_heap(words: &[u32], entry_point: &str, stage: Stage, spec: &HashMap<u32, Vec<u8>>, heap_lengths: HeapLengths) -> Result<ShaderInfo, ShaderError> {
    // (The same module is analyzed for each pipeline made of it: see [`Memo`].)
    let module = ModuleKey::new(words, entry_point, spec, Robust { heap_lengths, ..Default::default() });
    let hash = module_hash(&module, stage);
    let bytes = module.bytes();
    ANALYZED.get_or_make(hash, (module, stage), bytes, |_| SMALL_INPUTS, || analyze_now(words, entry_point, stage, spec, heap_lengths))
}

static ANALYZED: Memo<(ModuleKey, Stage), ShaderInfo> = Memo::new();

fn analyze_now(words: &[u32], entry_point: &str, stage: Stage, spec: &HashMap<u32, Vec<u8>>, heap_lengths: HeapLengths) -> Result<ShaderInfo, ShaderError> {
    // (A fragment shader is translated for multisampled draws too, which says whether it has effects on memory to make once.)
    let robust = Robust { ms_once: stage == Stage::Fragment, const_pool: true, heap_lengths, ..Default::default() };
    // (Arrays of images and samplers indexed apart have a pair for each image with each sampler; when they are too many for bound textures
    // and samplers, every lookup is made by hand.)
    let (st, needs_bindless) = match translate(words, entry_point, stage, spec, robust.clone()) {
        Err(e) if e.to_string().contains("too many combinations") => (translate(words, entry_point, stage, spec, Robust { pool_textures_from: 1, ..robust })?, true),
        r => (r?, false),
    };
    let table = st.descriptors.as_ref().expect("checked by translate");
    let mut resources: Vec<Resource> = Vec::new();
    for d in &table.entries {
        if resources.iter().any(|r| r.set == d.set && r.binding == d.binding) {
            continue;
        }
        let sparse = table.entries.iter().any(|e| e.set == d.set && e.binding == d.binding && st.sparse_tex.as_ref().is_some_and(|t| t.contains(&e.var)));
        resources.push(Resource { set: d.set, binding: d.binding, count: d.count, kind: resource_kind(&st, d)?, sparse });
    }
    resources.sort_by_key(|r| (r.set, r.binding));
    let mut sampler_pairs: Vec<SamplerPair> = Vec::new();
    for (tex, smp) in &table.sampler_pairs {
        let find = |var: &String, kind: DescriptorKind| table.entries.iter().find(|d| d.kind == kind && &d.var == var).map(|d| (d.set, d.binding));
        if let (Some(texture), Some(sampler)) = (find(tex, DescriptorKind::SampledImage), find(smp, DescriptorKind::Sampler)) {
            let pair = SamplerPair { texture, sampler };
            if !sampler_pairs.contains(&pair) {
                sampler_pairs.push(pair);
            }
        }
    }
    let mut element_pairs: Vec<ElementPair> = Vec::new();
    for (tex, smp) in &table.sampler_pairs {
        let find = |var: &String, kind: DescriptorKind| table.entries.iter().find(|d| d.kind == kind && &d.var == var).map(|d| (d.set, d.binding, d.element));
        if let (Some(texture), Some(sampler)) = (find(tex, DescriptorKind::SampledImage), find(smp, DescriptorKind::Sampler)) {
            let pair = ElementPair { texture, sampler };
            if !element_pairs.contains(&pair) {
                element_pairs.push(pair);
            }
        }
    }
    Ok(ShaderInfo {
        stage,
        entry_point: entry_point.to_string(),
        resources,
        sampler_pairs,
        element_pairs,
        push_constant_bytes: table.push_constants.iter().chain(&table.push_banks).map(|p| p.size.max(0) as u32).max().unwrap_or(0),
        push_banks: table.push_banks.iter().map(|p| p.bank).max().unwrap_or(0),
        inputs: io_vars(&st.inputs)?,
        outputs: io_vars(&st.outputs)?,
        input_interpolation: interpolations(&st.inputs),
        workgroup_size: [st.workgroup_size[0] as u32, st.workgroup_size[1] as u32, st.workgroup_size[2] as u32],
        builtins_in: st.builtin_inputs.iter().cloned().collect(),
        builtins_out: st.builtin_outputs.iter().cloned().collect(),
        // (An interface block declares the member whether or not the shader writes it.)
        writes_clip_distance: st.builtin_outputs.contains("gl_ClipDistance") && (stage == Stage::Mesh || st.body.contains("gl_ClipDistance")),
        tess: tess_facts(&st, stage),
        // (A mesh shader's size is a member of its outputs: the body has no `gl_PointSize =` to read.)
        point_size_one: st.mesh.is_none() && point_size_is_one(&st.body),
        xfb: xfb_layout(&st),
        subgroups: st.enables.iter().any(|e| e == "subgroups" || e == gl_shader::subgroup_emu::ENABLE),
        bindless_samplers: table.bindless_samplers.clone(),
        needs_bindless,
        per_vertex_inputs: per_vertex_locations(&st.inputs),
        workgroup_bytes: st.workgroup_bytes,
        barycentric_sampling: {
            let of = |name: &str| st.builtin_sampling.iter().find(|(n, _)| n == name).map_or("", |(_, s)| *s);
            (of("gl_BaryCoordEXT"), of("gl_BaryCoordNoPerspEXT"))
        },
        bda: st.enables.iter().any(|e| e == "bda"),
        bda_writes: st.enables.iter().any(|e| e == "bda_write"),
        abort: st.enables.iter().any(|e| e == "abort"),
        clock: st.enables.iter().any(|e| e == "_clock"),
        locks: st.enables.iter().any(|e| e == "_atomic64"),
        lock_space: st.enables.iter().find_map(|e| e.strip_prefix(gl_shader::spirv::frontend::calls_atomics::LOCKS_BY_ADDRESS)).map(str::to_string),
        ms_once: st.enables.iter().any(|e| e == "_ms_once"),
        const_pool: st.const_pool.as_slice().into(),
        open_heap: table.open_heap.clone(),
        interlock: st.interlock,
        post_depth_coverage: st.post_depth_coverage,
        early_fragment_tests: st.early_fragment_tests,
        early_and_late: st.enables.iter().any(|e| e == "_early_and_late"),
        depth_replacing: st.enables.iter().any(|e| e == "_depth_replacing"),
        effects: st.enables.iter().any(|e| e == "_effects"),
        discards: st.enables.iter().any(|e| e == "_discards"),
        tile: TileInfo {
            reads: table.tile_reads.iter().map(|t| TileReadFact { target: t.target, kind: sample_kind(t.sampled) }).collect(),
            non_coherent: table.tile_non_coherent,
        },
    })
}

/// The buffers the `Xfb` execution mode of the stage captures to.
fn xfb_layout(st: &TranslatedStage) -> Option<XfbLayout> {
    let decl = st.xfb_decl.as_ref()?;
    let n = decl.strides.len();
    let mut layout = XfbLayout { strides: vec![0; n], streams: vec![0; n] };
    for it in &decl.items {
        let b = it.buffer.max(0) as usize;
        if b < n {
            layout.strides[b] = decl.strides[b].max(0) as u32;
            layout.streams[b] = it.stream.unwrap_or(0).max(0) as u32;
        }
    }
    Some(layout)
}

/// Whether the only value the stage stores to `gl_PointSize` is the constant 1.
fn point_size_is_one(body: &str) -> bool {
    body.lines().filter_map(|l| l.trim().strip_prefix("gl_PointSize = ")).all(|rest| rest == "1.0f;")
}

fn tess_facts(st: &TranslatedStage, stage: Stage) -> Option<TessFacts> {
    use gl_shader::translator::stage_types::TessDomain;
    let t = st.tess.as_ref().filter(|_| matches!(stage, Stage::TessControl | Stage::TessEval))?;
    let prim = if t.point_mode {
        TessPrim::Points
    } else if t.domain == TessDomain::Isolines {
        TessPrim::Lines
    } else {
        TessPrim::Triangles
    };
    Some(TessFacts { out_vertices: t.out_vertices.max(0) as u32, prim })
}

fn sample_kind(s: SampledKind) -> SampleKind {
    match s {
        SampledKind::Float => SampleKind::Float,
        SampledKind::Int => SampleKind::Sint,
        SampledKind::Uint => SampleKind::Uint,
    }
}

fn image_dim(d: SamplerDim) -> Result<ImageDim, ShaderError> {
    match d {
        SamplerDim::D2 | SamplerDim::Rect => Ok(ImageDim::D2),
        SamplerDim::D3 => Ok(ImageDim::D3),
        SamplerDim::Cube => Ok(ImageDim::Cube),
        SamplerDim::D1 => Ok(ImageDim::D1),
        // A texel buffer is mirrored in a 2D texture.
        SamplerDim::Buffer => Ok(ImageDim::D2),
    }
}

fn sampled_facts(t: &SamplerType) -> Result<ImageFacts, ShaderError> {
    Ok(ImageFacts {
        sample_type: if t.shadow { SampleKind::Depth } else { sample_kind(t.s) },
        dim: image_dim(t.dim)?,
        arrayed: t.arrayed,
        multisampled: t.ms,
        format: None,
    })
}

/// The block variable `var` of the stage: its size and whether the shader writes it.
fn block_of(st: &TranslatedStage, var: &str) -> Result<(u32, bool), ShaderError> {
    let b = st.blocks.iter().find(|b| b.borrow().wgsl_var == var).ok_or_else(|| ShaderError::new(format!("no block for {var}")))?;
    let b = b.borrow();
    Ok((b.size.max(0) as u32, b.written))
}

fn resource_kind(st: &TranslatedStage, d: &DescriptorEntry) -> Result<ResourceKind, ShaderError> {
    let table = st.descriptors.as_ref().expect("checked by translate");
    let sampled = || d.sampler_type.as_ref().ok_or_else(|| ShaderError::new("a sampled image without a type"));
    Ok(match d.kind {
        DescriptorKind::UniformBuffer => ResourceKind::UniformBuffer { size: block_of(st, &d.var)?.0 },
        // (A very long array of buffers read through the arena.)
        DescriptorKind::StorageBuffer if d.var.is_empty() => ResourceKind::StorageBuffer { size: 0, writable: true },
        DescriptorKind::StorageBuffer => {
            // Every element of an array of buffers shares the binding: it is writable when any element is written.
            // (A mutable descriptor's binding can be declared as other kinds too, which are not blocks.)
            let mut writable = false;
            for e in table.entries.iter().filter(|e| e.set == d.set && e.binding == d.binding && e.kind == DescriptorKind::StorageBuffer && !e.var.is_empty()) {
                writable |= block_of(st, &e.var)?.1;
            }
            ResourceKind::StorageBuffer { size: block_of(st, &d.var)?.0, writable }
        }
        DescriptorKind::Tensor => {
            let mut writable = false;
            for e in table.entries.iter().filter(|e| e.set == d.set && e.binding == d.binding && e.kind == DescriptorKind::Tensor) {
                writable |= block_of(st, &e.var)?.1;
            }
            ResourceKind::Tensor { writable }
        }
        // A `samplerBuffer` is a sampled image of a texel buffer: the descriptor has no sampler.
        DescriptorKind::CombinedImageSampler | DescriptorKind::SampledImage if sampled()?.dim == SamplerDim::Buffer => {
            ResourceKind::UniformTexelBuffer(sampled_facts(sampled()?)?)
        }
        DescriptorKind::CombinedImageSampler => ResourceKind::CombinedImageSampler(sampled_facts(sampled()?)?),
        DescriptorKind::SampledImage => ResourceKind::SampledImage(sampled_facts(sampled()?)?),
        DescriptorKind::Sampler => ResourceKind::Sampler {
            comparison: table.entries.iter().filter(|e| e.set == d.set && e.binding == d.binding && e.kind == DescriptorKind::Sampler).any(|e| e.comparison),
        },
        DescriptorKind::InputAttachment => {
            ResourceKind::InputAttachment { index: d.input_attachment_index.unwrap_or(0), facts: sampled_facts(sampled()?)? }
        }
        // (A very long array of images read through the arena.)
        DescriptorKind::StorageImage if d.var.is_empty() => {
            let s = sampled()?;
            let facts = ImageFacts { sample_type: sample_kind(s.s), dim: image_dim(s.dim)?, arrayed: s.arrayed, multisampled: s.ms, format: None };
            ResourceKind::StorageImage(facts, StorageAccess::ReadWrite)
        }
        DescriptorKind::StorageImage => {
            let img = st.images.iter().find(|i| i.borrow().wgsl_var == d.var).ok_or_else(|| ShaderError::new(format!("no image for {}", d.var)))?;
            let img = img.borrow();
            let facts = ImageFacts {
                sample_type: sample_kind(img.ty.s),
                dim: image_dim(img.ty.dim)?,
                arrayed: img.ty.arrayed,
                multisampled: img.ty.ms,
                format: Some(img.format.clone()),
            };
            let access = match img.access.as_str() {
                "read" => StorageAccess::ReadOnly,
                "write" => StorageAccess::WriteOnly,
                _ => StorageAccess::ReadWrite,
            };
            if img.ty.dim == SamplerDim::Buffer && img.buffered {
                ResourceKind::BufferedTexelBuffer(facts)
            } else if img.ty.dim == SamplerDim::Buffer {
                ResourceKind::StorageTexelBuffer(facts, access)
            } else if img.buffered {
                ResourceKind::BufferedStorageImage(facts)
            } else {
                ResourceKind::StorageImage(facts, access)
            }
        }
    })
}

/// The interpolation attribute of each location the variables cover.
fn interpolations(vars: &[std::rc::Rc<std::cell::RefCell<InterfaceVar>>]) -> Vec<(u32, String)> {
    let mut out = Vec::new();
    for v in vars {
        let v = v.borrow();
        let Some(base) = v.location else { continue };
        let attr = crate::link::interpolation(&v);
        out.extend(io_leaves(&v.ty, &v.accessor).into_iter().map(|leaf| ((base + leaf.loc) as u32, crate::link::slot_interpolation(&attr, &leaf.ty))));
    }
    out.sort();
    out
}

/// One `IoVar` per location a variable covers (matrices and arrays take consecutive locations).
/// The locations of the per-vertex inputs.
fn per_vertex_locations(vars: &[std::rc::Rc<std::cell::RefCell<InterfaceVar>>]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    for v in vars.iter().map(|v| v.borrow()).filter(|v| v.per_vertex) {
        let Some(base) = v.location else { continue };
        for slot in io_slots(&io_leaves(&v.ty, &v.accessor)) {
            out.push((base + slot.loc) as u32);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn io_vars(vars: &[std::rc::Rc<std::cell::RefCell<InterfaceVar>>]) -> Result<Vec<IoVar>, ShaderError> {
    let mut out = Vec::new();
    for v in vars {
        let v = v.borrow();
        let Some(base) = v.location else { return Err(ShaderError::new(format!("interface variable {} has no location", v.name))) };
        for leaf in io_leaves(&v.ty, &v.accessor) {
            let (kind, components) = match &leaf.ty {
                GType::Scalar(k) => (*k, 1),
                GType::Vector(k, n) => (*k, *n),
                other => return Err(ShaderError::new(format!("unsupported interface type {other:?} of {}", v.name))),
            };
            let scalar = match kind {
                ScalarKind::Float => SampleKind::Float,
                ScalarKind::Int => SampleKind::Sint,
                ScalarKind::Uint => SampleKind::Uint,
                other => return Err(ShaderError::new(format!("unsupported interface scalar {other:?} of {}", v.name))),
            };
            out.push(IoVar { location: (base + leaf.loc) as u32, index: v.index.unwrap_or(0) as u32, scalar, components: components as u32, patch: v.patch });
        }
    }
    out.sort_by_key(|v| (v.location, v.index));
    Ok(out)
}
