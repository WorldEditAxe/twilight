//! Descriptor heaps (SPV_EXT_descriptor_heap). A module reaches the descriptors through two variables, the resource heap
//! and the sampler heap, which it indexes with `OpUntypedAccessChainKHR` like memory: an element of the heap is as far from
//! the heap's start as the strides of the array types (and the offsets of the structure members) between them say, and
//! what sits there is a descriptor of `DESCRIPTOR_SIZE` bytes.
//!
//! The pointer to such an element is a [`RawPtr`] of the pseudo variable [`RESOURCE_HEAP`] (or [`SAMPLER_HEAP`]) whose
//! offset is the byte offset in the heap. `OpBufferPointerEXT` turns the pointer to a buffer descriptor into a pointer
//! into the device address space (`varptr.rs`): the descriptor holds the buffer's device address, which the embedder maps
//! to the arena the shader reads and writes, and the heap itself is a buffer of that arena, at the offset the embedder
//! puts in `vk_state.heap`.
use std::collections::HashMap;
use std::rc::Rc;

use crate::spirv::spirv::{BuiltIn, Decoration, Instruction, Op, StorageClass as SC};

use super::base::SpirvFrontend;
use super::ir::*;
use super::varptr::BDA;

/// The size in bytes of a descriptor (`OpConstantSizeOfEXT` of any type; the embedder's `bufferDescriptorSize`,
/// `imageDescriptorSize` and `samplerDescriptorSize`).
pub const DESCRIPTOR_SIZE: i64 = 32;
/// The byte offset in a buffer descriptor of the buffer's device address (after the type tag and the format).
const DESCRIPTOR_ADDRESS: u32 = 8;
/// ... and of its range in bytes.
const DESCRIPTOR_RANGE: u32 = 16;
/// The ids of the variables `heap_resources` makes for arrays start here (a module's ids stay far below).
const SYNTHETIC_ID: u32 = 0x8000_0000;
/// How many elements of a run-time sized array of images, samplers or sampled texel buffers the code can index at run time, when
/// the embedder does not say how many the heap holds (`TranslateFeatures::heap_lengths`).
const HEAP_WINDOW: i64 = 16;
/// ... and of storage images and storage texel buffers (WebGPU binds fewer of them to a stage).
const HEAP_STORAGE_WINDOW: i64 = 4;
/// The pseudo variable of the pointers into the resource heap.
pub(crate) const RESOURCE_HEAP: &str = "heapres";
/// The pseudo variable of the pointers into the sampler heap.
pub(crate) const SAMPLER_HEAP: &str = "heapsmp";
/// The binding (in set 0) of the image or texel buffer the code reaches at a constant byte offset of the resource heap: this
/// plus the offset (below 4 MiB: a descriptor layout's binding numbers have 24 bits, `vk_shader::real_binding`). The embedder
/// gives such a binding the descriptor at that offset (a mapping of its own).
pub const NATIVE_RESOURCE_BINDING: u32 = 1 << 22;
/// ... and of a sampler at a constant byte offset of the sampler heap.
pub const NATIVE_SAMPLER_BINDING: u32 = 2 << 22;
/// The bits of such a binding that are the byte offset.
pub const NATIVE_OFFSET_MASK: u32 = (1 << 22) - 1;

impl SpirvFrontend {
    /// The strides and offsets the module names by the id of a constant (`ArrayStrideIdEXT`, `OffsetIdEXT`, possibly
    /// specialization constants) are the literal ones from here on, which is all the layout code knows.
    pub(crate) fn resolve_id_decorations(&mut self) -> R<()> {
        let strides: Vec<(u32, u32)> = self.decos.iter().filter_map(|(id, d)| Some((*id, *d.get(&Decoration::ArrayStrideIdEXT)?.first()?))).collect();
        for (id, c) in strides {
            let n = self.const_int(c)? as u32;
            self.decos.entry(id).or_default().insert(Decoration::ArrayStride, vec![n]);
        }
        let offsets: Vec<(u32, u32, u32)> = self
            .member_decos
            .iter()
            .flat_map(|(id, ms)| ms.iter().filter_map(move |(m, d)| Some((*id, *m, *d.get(&Decoration::OffsetIdEXT)?.first()?))))
            .collect();
        for (id, m, c) in offsets {
            let n = self.const_int(c)? as u32;
            self.member_decos.entry(id).or_default().entry(m).or_default().insert(Decoration::Offset, vec![n]);
        }
        // A member of a push constant block that names its byte of the bank (`MemberOffsetNV`) is at that offset.
        for ms in self.member_decos.values_mut() {
            for d in ms.values_mut() {
                if let Some(n) = d.get(&Decoration::MemberOffsetNV).cloned() {
                    d.entry(Decoration::Offset).or_insert(n);
                }
            }
        }
        Ok(())
    }

    /// The images and samplers the code reaches at constant offsets of the heaps become variables of their own, as if they were
    /// declared with a descriptor set and binding: the pointer `OpUntypedAccessChainKHR` makes is the variable (they have its id),
    /// and the binding is `NATIVE_RESOURCE_BINDING` or `NATIVE_SAMPLER_BINDING` plus the byte offset.
    pub(crate) fn heap_resources(&mut self, fns: &[Rc<SpvFn>]) -> R<()> {
        let heaps: HashMap<u32, &'static str> = self.globals.keys().filter_map(|id| Some((*id, self.heap_variable(*id)?))).collect();
        if heaps.is_empty() {
            return Ok(());
        }
        // The pointers the code makes of the heaps with constant indices: the heap and the byte offset.
        let mut at: HashMap<u32, (&'static str, i64)> = HashMap::new();
        for f in fns {
            for b in &f.blocks {
                for i in &b.body {
                    if !matches!(i.op, Op::UntypedAccessChainKHR | Op::UntypedInBoundsAccessChainKHR) {
                        continue;
                    }
                    let w = &i.w;
                    let (heap, mut off) = match (heaps.get(&w[3]), at.get(&w[3])) {
                        (Some(h), _) => (*h, 0),
                        (None, Some(&(h, o))) => (h, o),
                        _ => continue,
                    };
                    let mut ty = w[2];
                    let mut constant = true;
                    // The one index that is not a constant: into an array of images or samplers (the last index).
                    let mut dynamic: Option<(u32, u32)> = None;
                    let indices = w.sub(4);
                    for (k, ix) in indices.iter().enumerate() {
                        if !self.consts.contains_key(ix) {
                            let elem = match self.t(ty)? {
                                SType::Array { elem, .. } | SType::RuntimeArray { elem } => Some(elem),
                                _ => None,
                            };
                            match elem {
                                Some(e) if k + 1 == indices.len() && self.is_opaque_type(e) => dynamic = Some((ty, *ix)),
                                _ => constant = false,
                            }
                            break;
                        }
                        let c = self.const_int(*ix)? as i64;
                        match self.t(ty)? {
                            SType::Struct { members } => {
                                let Some(m) = members.get(c as usize).copied() else {
                                    constant = false;
                                    break;
                                };
                                off += self.member_deco0(ty, c as usize, Decoration::Offset).map(i64::from).unwrap_or(0);
                                ty = m;
                            }
                            SType::Array { elem, .. } | SType::RuntimeArray { elem } => {
                                off += c * self.deco0(ty, Decoration::ArrayStride).map(i64::from).unwrap_or(DESCRIPTOR_SIZE);
                                ty = elem;
                            }
                            _ => {
                                constant = false;
                                break;
                            }
                        }
                    }
                    if !constant {
                        continue;
                    }
                    if let Some((array, ix)) = dynamic {
                        if (0..=i64::from(NATIVE_OFFSET_MASK)).contains(&off) {
                            let g = self.heap_array(heap, off as u32, array);
                            self.heap_arrays.insert(w[1], (g, ix));
                        }
                        continue;
                    }
                    at.insert(w[1], (heap, off));
                    if !self.is_opaque_type(ty) || !(0..=i64::from(NATIVE_OFFSET_MASK)).contains(&off) {
                        continue;
                    }
                    // (The same image reached again is the variable of the first: two variables cannot have the binding.)
                    if let Some(&first) = self.heap_vars.get(&(heap, off as u32, ty)) {
                        self.heap_alias.insert(w[1], first);
                        continue;
                    }
                    self.heap_vars.insert((heap, off as u32, ty), w[1]);
                    let base = if heap == SAMPLER_HEAP { NATIVE_SAMPLER_BINDING } else { NATIVE_RESOURCE_BINDING };
                    let d = self.decos.entry(w[1]).or_default();
                    d.insert(Decoration::DescriptorSet, vec![0]);
                    d.insert(Decoration::Binding, vec![base + off as u32]);
                    self.globals.insert(w[1], Global { id: w[1], ty: w[0], pointee: ty, sc: SC::UniformConstant, init: None });
                }
            }
        }
        Ok(())
    }

    /// The variable for the array of images or samplers `array` that the heap holds from the byte `off` on: all of a sized array,
    /// as many elements of a run-time sized one as the embedder says the heap holds (else a window of its first elements).
    fn heap_array(&mut self, heap: &'static str, off: u32, array: u32) -> u32 {
        if let Some(&g) = self.heap_vars.get(&(heap, off, array)) {
            return g;
        }
        let base = if heap == SAMPLER_HEAP { NATIVE_SAMPLER_BINDING } else { NATIVE_RESOURCE_BINDING };
        let (elem, len) = match self.types.get(&array) {
            Some(SType::Array { elem, len }) => (*elem, *len),
            Some(SType::RuntimeArray { elem }) => {
                let storage = matches!(self.types.get(elem), Some(SType::Image { mode: 2, .. }));
                let window = if storage { HEAP_STORAGE_WINDOW } else { HEAP_WINDOW };
                if !self.heap_open.contains(&(base + off)) {
                    self.heap_open.push(base + off);
                }
                (*elem, self.features.heap_lengths.get(base + off).map_or(window, i64::from))
            }
            _ => unreachable!("checked by the caller"),
        };
        // (The ids of the variables made here are above any a module has.)
        let ids = self.heap_vars.len() as u32;
        let (g, ty) = (SYNTHETIC_ID + 2 * ids, SYNTHETIC_ID + 2 * ids + 1);
        self.heap_vars.insert((heap, off, array), g);
        self.types.insert(ty, SType::Array { elem, len });
        let d = self.decos.entry(g).or_default();
        d.insert(Decoration::DescriptorSet, vec![0]);
        d.insert(Decoration::Binding, vec![base + off]);
        self.globals.insert(g, Global { id: g, ty, pointee: ty, sc: SC::UniformConstant, init: None });
        g
    }

    /// The type of the image or sampler the untyped pointer parameter `pid` of a function is given, when every call gives it
    /// one of the variables of such a type (`None`: it is not one).
    pub(crate) fn untyped_opaque_param(&self, pid: u32) -> Option<u32> {
        let roots = self.param_roots.get(&pid)?;
        let ty = roots.iter().find_map(|r| self.globals.get(r).map(|g| g.pointee))?;
        self.is_opaque_type(ty).then_some(ty)
    }

    /// The pseudo variable of the heap the global `id` stands for (`None`: it is not a heap).
    pub(crate) fn heap_variable(&self, id: u32) -> Option<&'static str> {
        match self.deco0(id, Decoration::BuiltIn)? {
            BuiltIn::ResourceHeapEXT => Some(RESOURCE_HEAP),
            BuiltIn::SamplerHeapEXT => Some(SAMPLER_HEAP),
            _ => None,
        }
    }

    /// Declares the global `g` when it is one of the heaps. `false`: it is not.
    pub(crate) fn declare_heap(&mut self, g: &Global) -> R<bool> {
        let Some(var) = self.heap_variable(g.id) else { return Ok(false) };
        let mut p = Ptr::new(PKind::Raw, "", rep_nat(), g.pointee);
        p.raw = Some(Box::new(RawPtr::root(var)));
        self.global_vals.insert(g.id, Val::Ptr(p));
        Ok(true)
    }

    /// OpBufferPointerEXT: the pointer into the device address space the buffer descriptor at the heap element points to.
    pub(crate) fn buffer_pointer(&mut self, ins: &Instruction) -> R<()> {
        let w = &ins.w;
        let p = self.ptr_of(w[2])?;
        let Some(rp) = p.raw.as_deref().filter(|r| p.kind == PKind::Raw && r.var == RESOURCE_HEAP) else {
            return fail("OpBufferPointerEXT needs a pointer to a descriptor of the resource heap");
        };
        let Some(SType::Pointer { pointee, .. }) = self.types.get(&w[0]).cloned() else { return fail("OpBufferPointerEXT without a pointer type") };
        // (The address is the arena offset in its low word, the high word is the same for every address.)
        let at = rp.plus(i64::from(DESCRIPTOR_ADDRESS));
        let size = rp.plus(i64::from(DESCRIPTOR_RANGE));
        let (v, n) = (self.tr.fresh("hp"), self.tr.fresh("hn"));
        self.emit(&format!("let {v} = bda_ld(((vk_state.heap.x + {}) >> 2u));", at.off));
        // (A range of 4 GiB or more reads as the low word: a buffer that large is not addressed past it.)
        self.emit(&format!("let {n} = bda_ld(((vk_state.heap.x + {}) >> 2u));", size.off));
        self.bda_used = true;
        let mut q = Ptr::new(PKind::Raw, "", rep_nat(), pointee);
        q.raw = Some(Box::new(RawPtr { var: BDA.to_string(), off: v.clone(), off_c: None, wide: None, ms: None, rm: false, cstride: None, extent: Some((v, n)), guard: None }));
        self.values.insert(w[1], Val::Ptr(q));
        Ok(())
    }
}
