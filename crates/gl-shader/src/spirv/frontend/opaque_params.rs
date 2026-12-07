//! Images and samplers passed to functions (Vulkan environment): where the value of each parameter comes from.
//!
//! A parameter that every call passes the same image or sampler variable for is not a parameter at all: the function
//! reads the variable's own handles, so the descriptor's sampler state and its pairing with a sampler apply inside it too.
//! Parameters fed from different variables are WGSL parameters of the type the first use settles.
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::spirv::spirv::{Dim, Op};
use crate::translator::stage_types::SpirvEnv;
use crate::translator::symbols::Handle;
use crate::types::{GType, SamplerDim, SamplerType, SampledKind};

use super::base::SpirvFrontend;
use super::ir::*;

fn is_dref(op: u32) -> bool {
    matches!(
        op,
        Op::ImageSampleDrefImplicitLod
            | Op::ImageSampleDrefExplicitLod
            | Op::ImageSampleProjDrefImplicitLod
            | Op::ImageSampleProjDrefExplicitLod
            | Op::ImageDrefGather
            | Op::ImageSparseSampleDrefImplicitLod
            | Op::ImageSparseSampleDrefExplicitLod
            | Op::ImageSparseDrefGather
    )
}

impl SpirvFrontend {
    /// Follows the images and samplers of the functions `fns` through their calls: which variables each parameter can
    /// hold (`param_roots`), and which images and samplers are used with a depth comparison.
    pub(crate) fn scan_opaque_flow(&mut self, fns: &[Rc<SpvFn>]) {
        if self.env != SpirvEnv::Vulkan {
            return;
        }
        // The values passed for each parameter, the loads and access chains values come through, and the sampled images
        // (and images taken from them) the code builds.
        let mut call_args: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut passes: HashMap<u32, u32> = HashMap::new();
        let mut pairs: HashMap<u32, (u32, Option<u32>)> = HashMap::new();
        let mut drefs: Vec<u32> = Vec::new();
        // (An image of a heap that the code reaches again is the variable of the first time.)
        passes.extend(self.heap_alias.iter().map(|(a, first)| (*a, *first)));
        let (mut reads, mut writes, mut texel): (Vec<u32>, Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new(), Vec::new());
        for f in fns {
            for b in &f.blocks {
                for i in &b.body {
                    match i.op {
                        Op::FunctionCall => {
                            if let Some(callee) = self.functions.get(&i.w[2]) {
                                for (k, a) in i.w.sub(3).iter().enumerate() {
                                    if let Some((pid, _)) = callee.params.get(k) {
                                        call_args.entry(*pid).or_default().push(*a);
                                    }
                                }
                            }
                        }
                        Op::Load | Op::CopyObject | Op::AccessChain | Op::InBoundsAccessChain => {
                            passes.insert(i.w[1], i.w[2]);
                        }
                        Op::SampledImage => {
                            pairs.insert(i.w[1], (i.w[2], Some(i.w[3])));
                        }
                        Op::Image => {
                            pairs.insert(i.w[1], (i.w[2], None));
                        }
                        Op::ImageRead | Op::ImageSparseRead => reads.push(i.w[2]),
                        Op::ImageWrite => writes.push(i.w[0]),
                        Op::ImageTexelPointer => texel.push(i.w[2]),
                        Op::UntypedImageTexelPointerEXT => texel.push(i.w[3]),
                        // (An untyped pointer to a variable of its own, with no indices.)
                        Op::UntypedAccessChainKHR | Op::UntypedInBoundsAccessChainKHR if i.w.len() == 4 => {
                            passes.insert(i.w[1], i.w[3]);
                        }
                        op if is_dref(op) => drefs.push(i.w[2]),
                        _ => {}
                    }
                }
            }
        }
        // The variables (or other values nothing leads further back from) a value can be.
        let roots = |start: u32| -> Vec<u32> {
            let mut out: Vec<u32> = Vec::new();
            let mut seen: HashSet<u32> = HashSet::new();
            let mut stack = vec![start];
            while let Some(mut id) = stack.pop() {
                for _ in 0..64 {
                    match passes.get(&id) {
                        Some(p) => id = *p,
                        None => break,
                    }
                }
                match call_args.get(&id) {
                    Some(args) => {
                        if seen.insert(id) {
                            stack.extend(args.iter().copied());
                        }
                    }
                    None => {
                        if !out.contains(&id) {
                            out.push(id);
                        }
                    }
                }
            }
            out
        };
        // The image variables and the sampler variables a sampled image is made of.
        let targets = |id: u32| -> (Vec<u32>, Vec<u32>) {
            let (mut imgs, mut smps) = (Vec::new(), Vec::new());
            let mut work = roots(id);
            let mut guard = 0;
            while let Some(r) = work.pop() {
                guard += 1;
                if guard > 256 {
                    break;
                }
                match pairs.get(&r) {
                    Some((img, Some(smp))) => {
                        work.extend(roots(*img));
                        smps.extend(roots(*smp));
                    }
                    Some((x, None)) => work.extend(roots(*x)),
                    None => imgs.push(r),
                }
            }
            (imgs, smps)
        };
        let mut dref_imgs: Vec<u32> = Vec::new();
        let mut dref_smps: Vec<u32> = Vec::new();
        for d in drefs {
            let (imgs, smps) = targets(d);
            dref_imgs.extend(imgs);
            dref_smps.extend(smps);
        }
        // The storage images that are read, written or accessed atomically through parameters.
        for r in reads.into_iter().flat_map(|x| roots(x)) {
            self.image_reads.insert(r);
        }
        for r in writes.into_iter().flat_map(|x| roots(x)) {
            self.image_writes.insert(r);
        }
        for r in texel.into_iter().flat_map(|x| roots(x)) {
            self.image_atomics.insert(r);
        }
        let param_roots: Vec<(u32, Vec<u32>)> = call_args.keys().map(|pid| (*pid, roots(*pid))).collect();
        self.dref_images.extend(dref_imgs);
        self.dref_samplers.extend(dref_smps);
        self.param_roots.extend(param_roots);
    }

    /// The pointer to the image or sampler variable that every call passes for the parameter `pid`, if it is one variable
    /// of a single handle (the function then uses it directly and the calls leave the argument out).
    pub(crate) fn folded_param(&self, pid: u32) -> Option<Ptr> {
        if self.env != SpirvEnv::Vulkan {
            return None;
        }
        let [root] = self.param_roots.get(&pid)?.as_slice() else { return None };
        match self.global_vals.get(root)? {
            Val::Ptr(p) if p.kind == PKind::Handles && p.dyn_.is_none() && p.handle_type.is_some() && p.handles.as_ref().is_some_and(|h| h.len() == 1 && !h[0].is_bindless()) => {
                Some(p.clone())
            }
            _ => None,
        }
    }

    /// The pointer to the array of images or samplers that every call passes an element of for the parameter `pid`, if it is one
    /// array of more than one handle. The function takes the flat index of the element (`a<id>_i`) and picks the handle by it, as
    /// the code of a caller does for an element it indexes at run time: the handles of an array are variables of the module (a
    /// buffer of the texels of a storage image cannot be an argument), and the calls pass the index.
    pub(crate) fn folded_array_param(&self, pid: u32, ptype: u32) -> Option<Ptr> {
        if self.env != SpirvEnv::Vulkan {
            return None;
        }
        // (A parameter that is a pointer to an array, or to nothing typed, is not an element.)
        let ty = match self.types.get(&ptype)? {
            SType::Pointer { pointee, .. } if *pointee != UNTYPED => *pointee,
            SType::Pointer { .. } => return None,
            _ => ptype,
        };
        if matches!(self.types.get(&ty)?, SType::Array { .. } | SType::RuntimeArray { .. }) {
            return None;
        }
        let [root] = self.param_roots.get(&pid)?.as_slice() else { return None };
        match self.global_vals.get(root)? {
            Val::Ptr(p) if p.kind == PKind::Handles && p.dyn_.is_none() && p.handle_type.is_some() && p.handles.as_ref().is_some_and(|h| h.len() > 1 || h.first().is_some_and(|x| x.is_bindless())) => Some(p.clone()),
            _ => None,
        }
    }

    /// The code of the flat index of the element that an argument names, for a parameter folded to the array `root`: the index the
    /// argument has at run time, or the place of its handle in the array when it is a constant element.
    pub(crate) fn array_param_index(root: &Ptr, handles: &[Handle], dyn_: Option<&str>) -> R<String> {
        if let Some(d) = dyn_ {
            return Ok(d.to_string());
        }
        let all = root.handles.as_deref().unwrap_or_default();
        match handles.first().and_then(|h| all.iter().position(|a| a.tex == h.tex && a.smp == h.smp && a.layer == h.layer)) {
            Some(k) => Ok(format!("{k}i")),
            None => fail("an image or sampler argument that is not an element of the array its parameter is for"),
        }
    }

    /// The WGSL parameters (`a<id>_t`, `a<id>_s`) and the handle of the opaque parameter `pid` of type `ty` that is not
    /// one variable at every call.
    pub(crate) fn opaque_param(&self, pid: u32, ty: u32) -> R<(Vec<String>, HandleVal)> {
        use crate::translator::util::{sampler_wgsl_type, texture_wgsl_type};
        let pn = format!("a{pid}");
        let roots = self.param_roots.get(&pid).cloned().unwrap_or_default();
        let vulkan = self.env == SpirvEnv::Vulkan;
        Ok(match self.t(ty)? {
            SType::SampledImage { image } => {
                let gt = self.sampler_gtype(image)?;
                (
                    vec![format!("{pn}_t: {}", texture_wgsl_type(&gt)?), format!("{pn}_s: {}", sampler_wgsl_type(&gt))],
                    HandleVal { gt: GType::Sampler(gt), handles: vec![Handle { tex: format!("{pn}_t"), smp: format!("{pn}_s"), layer: None }], dyn_: None },
                )
            }
            // A sampled image on its own.
            SType::Image { dim, mode, .. } if vulkan && dim != Dim::SubpassData && mode != 2 => {
                let mut gt = self.sampler_gtype(ty)?;
                gt.shadow = roots.iter().any(|r| self.dref_images.contains(r));
                (
                    vec![format!("{pn}_t: {}", texture_wgsl_type(&gt)?)],
                    HandleVal { gt: GType::Sampler(gt), handles: vec![Handle { tex: format!("{pn}_t"), smp: String::new(), layer: None }], dyn_: None },
                )
            }
            // A sampler on its own (its type is that of the image it is paired with, which the calls decide).
            SType::Sampler if vulkan => {
                let gt = SamplerType { dim: SamplerDim::D2, arrayed: false, shadow: roots.iter().any(|r| self.dref_samplers.contains(r)), ms: false, s: SampledKind::Float, bh: false };
                (
                    vec![format!("{pn}_s: {}", sampler_wgsl_type(&gt))],
                    HandleVal { gt: GType::Sampler(gt), handles: vec![Handle { tex: String::new(), smp: format!("{pn}_s"), layer: None }], dyn_: None },
                )
            }
            _ => return fail("only images, samplers and combined image samplers can be passed to functions"),
        })
    }
}
