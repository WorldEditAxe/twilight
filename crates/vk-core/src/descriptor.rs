//! Descriptor set layouts, pools and sets, and their translation to WebGPU bind groups.
//!
//! A `VkDescriptorSet` is plain data (the descriptors written to it). The WebGPU bind group layouts are decided at
//! pipeline creation from what the shaders use ([`GroupSpec`]); at draw time the set is turned into a bind group
//! for the pipeline's layout, cached by (set, version, layout).

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupId, BindGroupLayoutRef, BindingResource, BufferId, CommandStream, FxHashMap, Resource, TextureViewId,
};
use vk_types::*;

use crate::device::Device;
use crate::handle::np_handle;
use crate::bufview::BufferView;
use crate::tensor::TensorView;
use crate::resource::{Buffer, ImageView, Sampler};
use crate::util::{diag, lock, slice};
use vk_shader::VK_STATE_BINDING;

// ---------------------------------------------------------------------------------------------------------------
// Layouts
// ---------------------------------------------------------------------------------------------------------------

pub struct LayoutBinding {
    pub binding: u32,
    pub ty: VkDescriptorType,
    pub count: u32,
    pub stages: VkShaderStageFlags,
    pub immutable_samplers: Vec<Arc<Sampler>>,
    /// The types a mutable binding (`VK_EXT_mutable_descriptor_type`) may hold; empty for any other binding.
    pub mutable: Vec<VkDescriptorType>,
    /// `VkDescriptorBindingFlags` (descriptor indexing).
    pub flags: VkDescriptorBindingFlags,
}

impl LayoutBinding {
    /// The binding's descriptors a set holds: all of them, but for a variable-count binding the count the set was allocated with.
    fn slots_in(&self, variable: Option<u32>) -> usize {
        match variable {
            Some(v) if self.flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT != 0 => v.min(self.count) as usize,
            _ => self.count as usize,
        }
    }

    /// A descriptor never written to is a null one: the binding is partially bound, or its count varies.
    fn may_be_unwritten(&self) -> bool {
        self.flags & (VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) != 0
    }
}

pub struct DescriptorSetLayout {
    pub id: u64,
    pub flags: VkDescriptorSetLayoutCreateFlags,
    /// Sorted by binding number.
    pub bindings: Vec<LayoutBinding>,
}

np_handle!(DescriptorSetLayout, VkDescriptorSetLayout);

impl DescriptorSetLayout {
    /// # Safety
    /// `ci` must be a valid create info; its immutable samplers must be live handles.
    pub unsafe fn from_create_info(dev: &Device, ci: &VkDescriptorSetLayoutCreateInfo) -> Result<Arc<DescriptorSetLayout>, VkResult> {
        let mut bindings = Vec::new();
        // SAFETY: a mutable binding's types are listed in the chained structure, in the order of the bindings.
        let lists = unsafe { crate::util::find::<VkMutableDescriptorTypeCreateInfoEXT>(ci.pNext) }
            .map(|m| unsafe { slice(m.pMutableDescriptorTypeLists, m.mutableDescriptorTypeListCount) });
        // SAFETY: the flags of the bindings are chained, in the order of the bindings.
        let binding_flags = unsafe { crate::util::find::<VkDescriptorSetLayoutBindingFlagsCreateInfo>(ci.pNext) }
            .map(|f| unsafe { slice(f.pBindingFlags, f.bindingCount) });
        // SAFETY: valid create info.
        for (n, b) in unsafe { slice(ci.pBindings, ci.bindingCount) }.iter().enumerate() {
            match b.descriptorType {
                VK_DESCRIPTOR_TYPE_SAMPLER
                | VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                | VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                | VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM
                | VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM
                | VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                | VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                | VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
                | VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
                | VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
                | VK_DESCRIPTOR_TYPE_TENSOR_ARM
                | VK_DESCRIPTOR_TYPE_MUTABLE_EXT => {}
                // The descriptor count of an inline uniform block is its size in bytes.
                VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK if b.descriptorCount % 4 == 0 => {}
                _ => return Err(VK_ERROR_FEATURE_NOT_PRESENT),
            }
            if bindings.iter().any(|x: &LayoutBinding| x.binding == b.binding) {
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            }
            let immutable_samplers = if b.pImmutableSamplers.is_null() {
                Vec::new()
            } else {
                // SAFETY: one sampler per descriptor.
                unsafe { slice(b.pImmutableSamplers, b.descriptorCount) }.iter().map(|&s| unsafe { Sampler::arc_from_vk(s) }).collect()
            };
            let mutable = match (b.descriptorType, lists.and_then(|l| l.get(n))) {
                // SAFETY: a list names `descriptorTypeCount` types.
                (VK_DESCRIPTOR_TYPE_MUTABLE_EXT, Some(l)) => unsafe { slice(l.pDescriptorTypes, l.descriptorTypeCount) }.to_vec(),
                _ => Vec::new(),
            };
            bindings.push(LayoutBinding {
                binding: b.binding,
                ty: b.descriptorType,
                count: b.descriptorCount,
                stages: b.stageFlags,
                immutable_samplers,
                mutable,
                flags: binding_flags.and_then(|f| f.get(n)).copied().unwrap_or(0),
            });
        }
        bindings.sort_by_key(|b| b.binding);
        Ok(Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: ci.flags, bindings }))
    }

    /// The layout binding of `binding`, which may be a shader's tagged one (see `vk_shader::tag_mutable_bindings`).
    pub fn find(&self, binding: u32) -> Option<(usize, &LayoutBinding)> {
        let binding = vk_shader::real_binding(binding);
        self.bindings.iter().enumerate().find(|(_, b)| b.binding == binding)
    }

    pub fn count_of_type(&self, ty: VkDescriptorType) -> u32 {
        self.bindings.iter().filter(|b| b.ty == ty).map(|b| b.count).sum()
    }

    /// The place, among the dynamic offsets a bind supplies for a set of this layout (the dynamic descriptors in order of
    /// binding number and element), of the dynamic descriptor `(binding, element)`; `None` for a static one.
    pub fn dynamic_index(&self, binding: u32, element: u32) -> Option<usize> {
        let binding = vk_shader::real_binding(binding);
        let mut before = 0usize;
        for b in &self.bindings {
            let dynamic = matches!(b.ty, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
            if b.binding == binding {
                return dynamic.then_some(before + element as usize);
            }
            if dynamic {
                before += b.count as usize;
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Sets
// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone)]
pub enum Descriptor {
    None,
    Buffer { buffer: Arc<Buffer>, offset: u64, range: u64 },
    Image { view: Option<Arc<ImageView>>, sampler: Option<Arc<Sampler>> },
    TexelBuffer(Arc<BufferView>),
    Tensor(Arc<TensorView>),
    /// The bytes of an inline uniform block (the binding's only element).
    Inline(Vec<u8>),
}

pub struct SetData {
    /// Bumped by every update (a cached bind group is for one version).
    pub version: u64,
    /// One entry per layout binding (same order), one descriptor per array element.
    pub slots: Vec<Vec<Descriptor>>,
    /// The type each descriptor of a mutable binding was written as (0 until it is); empty for the other bindings.
    pub types: Vec<Vec<VkDescriptorType>>,
}

impl SetData {
    /// The type of the descriptor `element` of the layout binding `bi`: the binding's own, else what it was written as.
    pub fn type_at(&self, layout: &DescriptorSetLayout, bi: usize, element: usize) -> VkDescriptorType {
        match layout.bindings.get(bi) {
            Some(b) if b.ty == VK_DESCRIPTOR_TYPE_MUTABLE_EXT => self.types.get(bi).and_then(|t| t.get(element)).copied().unwrap_or(0),
            Some(b) => b.ty,
            None => 0,
        }
    }
}

pub struct DescriptorSet {
    pub id: u64,
    pub layout: Arc<DescriptorSetLayout>,
    pub data: Mutex<SetData>,
}

np_handle!(DescriptorSet, VkDescriptorSet);

impl DescriptorSet {
    pub fn new(dev: &Device, layout: &Arc<DescriptorSetLayout>) -> Arc<DescriptorSet> {
        Self::with_variable_count(dev, layout, None)
    }

    /// A set whose variable-count binding (the last of the layout) holds `variable` descriptors.
    pub fn with_variable_count(dev: &Device, layout: &Arc<DescriptorSetLayout>, variable: Option<u32>) -> Arc<DescriptorSet> {
        let slots: Vec<Vec<Descriptor>> = layout
            .bindings
            .iter()
            .map(|b| match b.ty {
                VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => vec![Descriptor::Inline(vec![0; b.count as usize])],
                // A sampler fixed by the layout needs no write (an update through a template may leave it out).
                VK_DESCRIPTOR_TYPE_SAMPLER if !b.immutable_samplers.is_empty() => {
                    (0..b.slots_in(variable)).map(|i| Descriptor::Image { view: None, sampler: b.immutable_samplers.get(i).cloned() }).collect()
                }
                _ => vec![Descriptor::None; b.slots_in(variable)],
            })
            .collect();
        let types: Vec<Vec<VkDescriptorType>> = layout.bindings.iter().zip(&slots).map(|(b, s)| if b.ty == VK_DESCRIPTOR_TYPE_MUTABLE_EXT { vec![0; s.len()] } else { Vec::new() }).collect();
        Arc::new(DescriptorSet { id: dev.next_id(), layout: layout.clone(), data: Mutex::new(SetData { version: 1, slots, types }) })
    }
}

pub struct DescriptorPool {
    pub flags: VkDescriptorPoolCreateFlags,
    pub max_sets: u32,
    /// The pool sizes, with the types a mutable one may hold.
    sizes: Vec<PoolSize>,
    inner: Mutex<PoolInner>,
}

struct PoolSize {
    ty: VkDescriptorType,
    count: u32,
    mutable: Vec<VkDescriptorType>,
}

#[derive(Default)]
struct PoolInner {
    /// Each set, with the descriptors it took from each pool size (`(index into sizes, count)`).
    sets: Vec<(VkDescriptorSet, Vec<(usize, u32)>)>,
    /// Descriptors taken from each pool size.
    used: Vec<u32>,
}

np_handle!(DescriptorPool, VkDescriptorPool);

impl DescriptorPool {
    /// # Safety
    /// `ci` must be a valid create info.
    pub unsafe fn from_create_info(ci: &VkDescriptorPoolCreateInfo) -> Arc<DescriptorPool> {
        // SAFETY: a mutable pool size's types are listed in the chained structure, in the order of the sizes.
        let lists = unsafe { crate::util::find::<VkMutableDescriptorTypeCreateInfoEXT>(ci.pNext) }
            .map(|m| unsafe { slice(m.pMutableDescriptorTypeLists, m.mutableDescriptorTypeListCount) });
        // SAFETY: valid create info.
        let sizes: Vec<PoolSize> = unsafe { slice(ci.pPoolSizes, ci.poolSizeCount) }
            .iter()
            .enumerate()
            .map(|(n, s)| PoolSize {
                ty: s.r#type,
                count: s.descriptorCount,
                mutable: match (s.r#type, lists.and_then(|l| l.get(n))) {
                    // SAFETY: a list names `descriptorTypeCount` types.
                    (VK_DESCRIPTOR_TYPE_MUTABLE_EXT, Some(l)) => unsafe { slice(l.pDescriptorTypes, l.descriptorTypeCount) }.to_vec(),
                    _ => Vec::new(),
                },
            })
            .collect();
        let used = vec![0; sizes.len()];
        Arc::new(DescriptorPool { flags: ci.flags, max_sets: ci.maxSets, sizes, inner: Mutex::new(PoolInner { sets: Vec::new(), used }) })
    }

    /// Whether the pool size `s` can hold descriptors of the layout binding `b`: a size of the binding's type, a mutable size
    /// that lists every type the binding may be (or its type, for a binding of one type; a mutable size without a list holds
    /// any type), or for a mutable binding a size of one of its types.
    fn holds(s: &PoolSize, b: &LayoutBinding) -> bool {
        if s.ty == VK_DESCRIPTOR_TYPE_MUTABLE_EXT {
            let listed = |t: &VkDescriptorType| s.mutable.is_empty() || s.mutable.contains(t);
            return if b.ty == VK_DESCRIPTOR_TYPE_MUTABLE_EXT { b.mutable.iter().all(listed) } else { listed(&b.ty) };
        }
        s.ty == b.ty || b.ty == VK_DESCRIPTOR_TYPE_MUTABLE_EXT && b.mutable.contains(&s.ty)
    }

    /// Allocates a set (`VK_ERROR_OUT_OF_POOL_MEMORY` when the pool's sets are used up); `variable` is the count of the
    /// layout's variable-count binding.
    pub fn allocate(&self, dev: &Device, layout: &Arc<DescriptorSetLayout>, variable: Option<u32>) -> Result<VkDescriptorSet, VkResult> {
        let mut p = lock(&self.inner);
        // (`VK_NV_descriptor_pool_overallocation`: a pool made to may have more sets, or more descriptors, than it was told.)
        if p.sets.len() as u32 >= self.max_sets && self.flags & VK_DESCRIPTOR_POOL_CREATE_ALLOW_OVERALLOCATION_SETS_BIT_NV == 0 {
            return Err(VK_ERROR_OUT_OF_POOL_MEMORY);
        }
        // Each binding takes its descriptors from the sizes that hold it, the size of its own type first.
        let mut used = p.used.clone();
        let mut taken: Vec<(usize, u32)> = Vec::new();
        for b in &layout.bindings {
            let mut left = if b.flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT != 0 { variable.unwrap_or(0).min(b.count) } else { b.count };
            let own = self.sizes.iter().enumerate().filter(|(_, s)| s.ty == b.ty);
            let others = self.sizes.iter().enumerate().filter(|(_, s)| s.ty != b.ty);
            for (i, s) in own.chain(others).filter(|(_, s)| Self::holds(s, b)) {
                let n = left.min(s.count - used[i]);
                used[i] += n;
                left -= n;
                if n > 0 {
                    taken.push((i, n));
                }
            }
            // (Descriptors past the pool's sizes do not stop the allocation: the specification only says it may fail, and
            // the drivers applications are written against count sets alone. The conformance tests of
            // `VK_NV_raw_access_chains` take two sets of a binding from a pool that holds one.)
        }
        p.used = used;
        // (A set made without a count has none of the variable-count binding's descriptors.)
        let h = DescriptorSet::with_variable_count(dev, layout, Some(variable.unwrap_or(0))).into_vk();
        p.sets.push((h, taken));
        Ok(h)
    }

    /// `vkFreeDescriptorSets`.
    pub fn free(&self, set: VkDescriptorSet) {
        let mut p = lock(&self.inner);
        if let Some(i) = p.sets.iter().position(|&(s, _)| s == set) {
            let (_, taken) = p.sets.swap_remove(i);
            for (size, n) in taken {
                p.used[size] = p.used[size].saturating_sub(n);
            }
            // SAFETY: the pool owns the handle's reference; the handle is not used afterwards.
            unsafe { DescriptorSet::destroy_vk(set) };
        }
    }

    /// `vkResetDescriptorPool` and destruction: frees every set.
    pub fn reset(&self) {
        let mut p = lock(&self.inner);
        for (s, _) in p.sets.drain(..) {
            // SAFETY: the pool owns the handle's reference.
            unsafe { DescriptorSet::destroy_vk(s) };
        }
        p.used.iter_mut().for_each(|u| *u = 0);
    }

    pub fn allocated(&self) -> usize {
        lock(&self.inner).sets.len()
    }
}

impl Drop for DescriptorPool {
    fn drop(&mut self) {
        self.reset();
    }
}

fn descriptor_from_image_info(ty: VkDescriptorType, info: &VkDescriptorImageInfo, immutable: Option<&Arc<Sampler>>) -> Descriptor {
    // (The handles a type does not use are ignored, whatever they hold: an application writes an input attachment with any sampler.)
    let uses_sampler = matches!(ty, VK_DESCRIPTOR_TYPE_SAMPLER | VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    // SAFETY: handles in descriptor writes that the type uses are live (or null).
    let sampler = match immutable {
        Some(s) => Some(s.clone()),
        None if uses_sampler && !info.sampler.is_null() => Some(unsafe { Sampler::arc_from_vk(info.sampler) }),
        None => None,
    };
    let view = (ty != VK_DESCRIPTOR_TYPE_SAMPLER && !info.imageView.is_null()).then(|| unsafe { ImageView::arc_from_vk(info.imageView) });
    image_descriptor(ty, view, sampler)
}

/// The descriptor of type `ty` (an image or sampler type) made of `view` and `sampler`.
pub fn image_descriptor(ty: VkDescriptorType, view: Option<Arc<ImageView>>, sampler: Option<Arc<Sampler>>) -> Descriptor {
    // (A sliced view of a 3D image is limited to its slices as a storage image only.)
    let view = if ty == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE { view } else { view.map(|v| v.whole.clone().unwrap_or(v)) };
    match ty {
        VK_DESCRIPTOR_TYPE_SAMPLER => Descriptor::Image { view: None, sampler },
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER => Descriptor::Image { view, sampler },
        // (The sampler of the info is ignored for the other types: a separate image is sampled with the sampler the shader
        // pairs it with.)
        _ => Descriptor::Image { view, sampler: None },
    }
}

/// Writes `bytes` at byte `offset` of the inline uniform block `binding` of `set`.
pub fn write_inline(set: &DescriptorSet, binding: u32, offset: usize, bytes: &[u8]) {
    let mut data = lock(&set.data);
    let Some((bi, _)) = set.layout.find(binding) else { return };
    if let Some(Descriptor::Inline(block)) = data.slots.get_mut(bi).and_then(|s| s.get_mut(0)) {
        let end = (offset + bytes.len()).min(block.len());
        if offset < end {
            block[offset..end].copy_from_slice(&bytes[..end - offset]);
        }
    }
    data.version += 1;
}

/// `vkUpdateDescriptorSets`.
///
/// # Safety
/// The structures must be valid and refer to live objects.
pub unsafe fn update_sets(writes: &[VkWriteDescriptorSet], copies: &[VkCopyDescriptorSet]) {
    for w in writes {
        // SAFETY: a valid write refers to a live set.
        let set = unsafe { DescriptorSet::from_vk(w.dstSet) };
        if w.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK {
            // SAFETY: an inline write chains the data it writes.
            if let Some(block) = unsafe { crate::util::find::<VkWriteDescriptorSetInlineUniformBlock>(w.pNext) } {
                // SAFETY: `pData` holds `dataSize` bytes.
                let bytes = unsafe { slice(block.pData as *const u8, block.dataSize) };
                write_inline(&set, w.dstBinding, w.dstArrayElement as usize, bytes);
            }
            continue;
        }
        let mut data = lock(&set.data);
        let Some((mut bi, _)) = set.layout.find(w.dstBinding) else { continue };
        let mut element = w.dstArrayElement as usize;
        for i in 0..w.descriptorCount as usize {
            while bi < set.layout.bindings.len() && element >= set.layout.bindings[bi].count as usize {
                element -= set.layout.bindings[bi].count as usize;
                bi += 1;
            }
            let Some(b) = set.layout.bindings.get(bi) else { break };
            let d = match w.descriptorType {
                VK_DESCRIPTOR_TYPE_SAMPLER
                | VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                | VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                | VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM
                | VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM
                | VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                | VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT => {
                    // SAFETY: one image info per descriptor.
                    let info = unsafe { &*w.pImageInfo.add(i) };
                    descriptor_from_image_info(w.descriptorType, info, b.immutable_samplers.get(element))
                }
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                | VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => {
                    // SAFETY: one buffer info per descriptor.
                    let info = unsafe { &*w.pBufferInfo.add(i) };
                    if info.buffer.is_null() {
                        Descriptor::None
                    } else {
                        // SAFETY: a live buffer handle.
                        Descriptor::Buffer { buffer: unsafe { Buffer::arc_from_vk(info.buffer) }, offset: info.offset, range: info.range }
                    }
                }
                VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => {
                    // SAFETY: one buffer view per descriptor.
                    let view = unsafe { *w.pTexelBufferView.add(i) };
                    if view.is_null() {
                        Descriptor::None
                    } else {
                        // SAFETY: a live buffer view handle.
                        Descriptor::TexelBuffer(unsafe { BufferView::arc_from_vk(view) })
                    }
                }
                VK_DESCRIPTOR_TYPE_TENSOR_ARM => {
                    // SAFETY: a tensor write chains the views it writes, one per descriptor.
                    match unsafe { crate::util::find::<VkWriteDescriptorSetTensorARM>(w.pNext) } {
                        Some(t) if i < t.tensorViewCount as usize && !unsafe { *t.pTensorViews.add(i) }.is_null() => {
                            // SAFETY: a live tensor view handle.
                            Descriptor::Tensor(unsafe { TensorView::arc_from_vk(*t.pTensorViews.add(i)) })
                        }
                        _ => Descriptor::None,
                    }
                }
                _ => Descriptor::None,
            };
            if let Some(slot) = data.slots[bi].get_mut(element) {
                *slot = d;
                if let Some(t) = data.types[bi].get_mut(element) {
                    *t = w.descriptorType;
                }
            }
            element += 1;
        }
        data.version += 1;
    }
    for c in copies {
        // SAFETY: valid copies refer to live sets.
        let (src, dst) = unsafe { (DescriptorSet::from_vk(c.srcSet), DescriptorSet::from_vk(c.dstSet)) };
        if src.layout.find(c.srcBinding).is_some_and(|(_, b)| b.ty == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
            // The count is a number of bytes.
            let bytes = {
                let sd = lock(&src.data);
                let Some((bi, _)) = src.layout.find(c.srcBinding) else { continue };
                match sd.slots.get(bi).and_then(|s| s.first()) {
                    Some(Descriptor::Inline(block)) => {
                        let start = (c.srcArrayElement as usize).min(block.len());
                        block[start..(start + c.descriptorCount as usize).min(block.len())].to_vec()
                    }
                    _ => continue,
                }
            };
            write_inline(&dst, c.dstBinding, c.dstArrayElement as usize, &bytes);
            continue;
        }
        let items: Vec<(Descriptor, VkDescriptorType)> = {
            let sd = lock(&src.data);
            let Some((mut bi, _)) = src.layout.find(c.srcBinding) else { continue };
            let mut element = c.srcArrayElement as usize;
            let mut out = Vec::new();
            for _ in 0..c.descriptorCount {
                while bi < src.layout.bindings.len() && element >= src.layout.bindings[bi].count as usize {
                    element -= src.layout.bindings[bi].count as usize;
                    bi += 1;
                }
                let Some(slot) = sd.slots.get(bi) else { break };
                out.push((slot.get(element).cloned().unwrap_or(Descriptor::None), sd.type_at(&src.layout, bi, element)));
                element += 1;
            }
            out
        };
        let mut dd = lock(&dst.data);
        let Some((mut bi, _)) = dst.layout.find(c.dstBinding) else { continue };
        let mut element = c.dstArrayElement as usize;
        for (item, ty) in items {
            while bi < dst.layout.bindings.len() && element >= dst.layout.bindings[bi].count as usize {
                element -= dst.layout.bindings[bi].count as usize;
                bi += 1;
            }
            let Some(slot) = dd.slots.get_mut(bi) else { break };
            if let Some(slot) = slot.get_mut(element) {
                *slot = item;
                if let Some(t) = dd.types[bi].get_mut(element) {
                    *t = ty;
                }
            }
            element += 1;
        }
        dd.version += 1;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Bind groups
// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EntryKind {
    UniformBuffer,
    StorageBuffer,
    /// A tensor (`VK_ARM_tensors`): its elements are bound as a storage buffer, its shape is in its state record.
    Tensor,
    SampledImage,
    CombinedImageSampler,
    Sampler,
    StorageImage,
    InputAttachment,
    UniformTexelBuffer,
    StorageTexelBuffer,
    /// A storage image the shader uses with atomics: bound as a buffer copy of its texels.
    BufferedStorageImage,
    /// A storage texel buffer the shader uses with atomics: bound as the buffer itself.
    BufferedTexelBuffer,
    /// The table (binding 0) or the texels (binding 1) of the images a pipeline reads by hand (see `crate::bindless`).
    Bindless,
}

/// One WebGPU binding of a group, and the Vulkan descriptor that fills it.
#[derive(Clone, Debug)]
pub struct GroupEntry {
    /// The Vulkan descriptor set of the descriptor (several sets share a group when the pipeline has more sets than the
    /// device has groups: their bindings take slots one after the other).
    pub set: u32,
    pub binding: u32,
    pub element: u32,
    pub slot: u32,
    pub sampler_slot: Option<u32>,
    pub kind: EntryKind,
    pub dynamic: bool,
    /// A storage buffer the shader writes.
    pub writable: bool,
    /// A float-sampled texture (its bind group layout entry is `float`, or `unfilterable-float` in a variant).
    pub float_sampled: bool,
    /// The variant binds this texture as `unfilterable-float` and its sampler as non-filtering.
    pub nonfiltering: bool,
    /// An integer cube map, bound as the 2D array of its faces.
    pub faces: bool,
    /// The bytes of a buffer's block type in the shader (WGSL rounds a structure up to its alignment, and a binding
    /// smaller than that is invalid, even where the data is not). A storage binding is made that large when the
    /// buffer has the room, a uniform one is served from a larger copy (see `Exec::plan_buffer_scope`).
    pub min_size: u64,
    /// The sampler of a combined image sampler has a Y'CbCr conversion: the conversion and the slots (of the group) of the
    /// textures of the planes after the first.
    pub ycbcr: Option<(vk_shader::ycbcr::Conversion, Vec<u32>)>,
    /// The slot of the 2D array of the faces of a float cube map, which a sampler with a reduction mode reads by hand.
    pub cube_faces: Option<u32>,
    /// The slot of the residency record of the view of a sparse image the shader asks about (see
    /// `vk_shader::BindingEntry::residency`), a read-only storage buffer.
    pub residency: Option<u32>,
    /// An input attachment the shader reads at a sample of its choice (`subpassInputMS`): bound as the array of the samples of the
    /// layer being rendered.
    pub sample_array: bool,
    /// A storage buffer of a pipeline with 64-bit indexing: the WebGPU bindings its range is spread over, in the slots `slot` to
    /// `slot + windows - 1` (see `crate::windows`; 0: one binding, as any other).
    pub windows: u32,
    /// An element of an array of buffered storage images or texel buffers that share one buffer (see `vk_shader::Robust::pooled_images`): all its
    /// elements have the slot of the first, which binds the pool the texels of the elements are mirrored in (the snapshot of the
    /// binding's first element, `Exec::mirror_storage_images`).
    /// So is a tensor of a pipeline that pools all its tensors (`vk_shader::Robust::pooled_tensors`), whichever binding it is in: all have the
    /// slot of the first, in the state group, and the pool is the snapshot of each binding's first element (`Exec::mirror_tensor_pool`).
    pub pooled: bool,
}

/// What a pipeline expects in WebGPU group `group`.
#[derive(Clone)]
pub struct GroupSpec {
    pub group: u32,
    pub bgl: BindGroupLayoutRef,
    pub desc: gpu::BindGroupLayoutDesc,
    /// Equal layouts filled from the same descriptors have equal ids (cache key).
    pub layout_id: u64,
    pub entries: Vec<GroupEntry>,
    /// The group also holds the push constant / state buffer (dynamic offset, last).
    pub with_state: bool,
    /// The group also holds the device address arena (`VK_ARENA_BINDING`).
    pub with_arena: bool,
    /// The windows of the arena it binds (see `vk_shader::BindingMap::bda_windows`).
    pub arena_windows: u32,
    /// ... and a stage of the pipeline stores through addresses (else the buffers need not be copied back).
    pub arena_writable: bool,
    /// The group also holds the fault buffer of the device (`VK_ABORT_BINDING`): a stage of the pipeline can abort.
    pub with_abort: bool,
    /// The group also holds the lock of the 64-bit atomic operations (`VK_LOCKS_BINDING`).
    pub with_locks: bool,
    /// The group also holds the workgroup memory of a compute shader (`VK_WORKGROUP_BINDING`).
    pub with_workgroup: bool,
    /// The group also holds the constant pools of the stages (`vk_shader::consts_binding`), the buffers that hold their words.
    pub consts: Vec<(u32, BufferId)>,
    /// The group also holds the records of the fragments of multisampled draws (`VK_MS_BINDING`): the fragment shader makes its
    /// effects on memory once for each fragment.
    pub with_ms: bool,
    /// The group also holds the invocation counter of the device (`vk_shader::VK_COUNT_BINDING`, see `crate::exact_count`): the
    /// fragment modules of the draws made while a pipeline statistics query counts fragment shader invocations add to it.
    pub with_count: bool,
    /// Bytes of that buffer's range (header and sampler state records, rounded up to the offset alignment).
    pub state_bytes: u64,
    /// Bytes of the draw block the group also holds (`vk_shader::VK_DRAW_BINDING`, in the state buffer, with a dynamic offset of
    /// its own ahead of the state record's): 0 when it holds none (the push constants and draw parameters are in the record).
    pub draw_bytes: u64,
    /// The textures the fragment shader reads the destination in (see [`DstEntry`]); only the state group has any.
    pub dst: Vec<DstEntry>,
    /// The texture of the state group that holds the shading rate attachment of the draw (`VK_KHR_fragment_shading_rate`),
    /// bound under the key `(RATE_SET, slot, 0)` of the views [`bind_group`] is given (a null texture when none).
    pub rate: Option<u32>,
    /// ... and the one that holds the fragment density map (`VK_EXT_fragment_density_map`), bound under `(RATE_SET, slot, 0)` too.
    pub density: Option<u32>,
}

/// A texture of the state group that holds what an attachment had before the draw, for the fragment shader to combine
/// its output with (the depth bounds test, logical operations and the advanced blend operations): a copy the draw
/// takes, bound under the key `(u32::MAX, slot, 0)` of the views [`bind_group`] is given (a null texture when none).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DstEntry {
    pub slot: u32,
    /// The fragment output location of the color target; `None` for the depth attachment.
    pub location: Option<u32>,
    /// The texture holds the copy of an attachment the fragment shader reads as a tile image (`VK_EXT_shader_tile_image`) or tests the
    /// samples of its pixel against (post-depth coverage), a 2D array of the layers of the samples (taken once for the draw of a layer:
    /// see `Exec::snapshot_tiles`), not the destination.
    pub tile: Option<vk_shader::TileTarget>,
    /// The texture holds the copy of the stencil aspect (`location` is `None` for it too: it is the depth attachment's other aspect).
    pub stencil: bool,
}

/// The set number of the keys of the views of [`DstEntry`] textures.
pub const DST_SET: u32 = u32::MAX;

/// The set number of the key of the view of the shading rate attachment (see [`GroupSpec::rate`]).
pub const RATE_SET: u32 = u32::MAX - 1;

impl GroupSpec {
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && !self.with_state
    }

    /// The Vulkan descriptor sets the group's entries come from, in order.
    pub fn sets(&self) -> Vec<u32> {
        let mut sets: Vec<u32> = self.entries.iter().filter(|e| e.kind != EntryKind::Bindless).map(|e| e.set).collect();
        sets.dedup();
        sets
    }
}

/// The WebGPU group a pipeline's own passes (vertex pulling, tessellation, geometry, transform feedback) bind their
/// buffers in: the first group the shaders use no descriptors in, else one past the last (which a device with as many
/// groups as the application's sets has no room for).
pub fn extra_group_index(specs: &[GroupSpec]) -> u32 {
    specs.iter().position(GroupSpec::is_empty).unwrap_or(specs.len()) as u32
}

/// The layouts of a pass over the application's groups with the pass's own group `extra` at `extra_group`.
pub fn pass_layouts(groups: &[GroupSpec], extra_group: u32, extra: &BindGroupLayoutRef) -> Vec<BindGroupLayoutRef> {
    let app: Vec<BindGroupLayoutRef> = groups.iter().map(|g| g.bgl.clone()).collect();
    pass_layouts_of(&app, extra_group, extra)
}

/// [`pass_layouts`] over the application's layouts.
pub fn pass_layouts_of(app: &[BindGroupLayoutRef], extra_group: u32, extra: &BindGroupLayoutRef) -> Vec<BindGroupLayoutRef> {
    let mut bgls = app.to_vec();
    match bgls.get_mut(extra_group as usize) {
        Some(slot) => *slot = extra.clone(),
        None => bgls.push(extra.clone()),
    }
    bgls
}

impl GroupSpec {
    /// The group as a pass that runs the shader of one stage uses it, `map` being the bindings that stage was generated
    /// against and `used` the descriptors it names: only what the shader declares is in the layout (WebGPU counts every
    /// entry visible to a stage against its per-stage limits, whether the shader uses it or not). The slots are the group's
    /// own, so the shader's module needs no other generation; the textures only the fragment shader reads are not there.
    fn restricted(&self, dev: &Device, map: &vk_shader::BindingMap, used: &HashSet<(u32, u32, u32)>) -> GroupSpec {
        let entries: Vec<GroupEntry> = self.entries.iter().filter(|e| used.contains(&(e.set, e.binding, e.element)) || (e.kind == EntryKind::Bindless && map.bindless.is_some())).cloned().collect();
        let mut slots: HashSet<u32> = HashSet::new();
        for e in &entries {
            slots.insert(e.slot);
            slots.extend(e.sampler_slot.into_iter().chain(e.cube_faces).chain(e.residency));
            // (And the windows after a windowed storage buffer's own slot.)
            slots.extend((1..e.windows).map(|w| e.slot + w));
            slots.extend(e.ycbcr.iter().flat_map(|(_, planes)| planes.iter().copied()));
        }
        let (with_arena, with_abort, with_locks) = (self.with_arena && map.bda.is_some(), self.with_abort && map.abort.is_some(), self.with_locks && map.locks.is_some());
        let consts: Vec<(u32, BufferId)> = self.consts.iter().copied().filter(|(binding, _)| map.consts.is_some_and(|(_, b)| b == *binding)).collect();
        let keeps = |binding: u32| {
            slots.contains(&binding)
                || (binding == VK_STATE_BINDING && self.with_state)
                || (binding == vk_shader::VK_DRAW_BINDING && self.with_state && self.draw_bytes > 0)
                || (binding == vk_shader::VK_ARENA_BINDING && with_arena)
                || (with_arena && (vk_shader::VK_ARENA_MORE_BINDING..vk_shader::VK_ARENA_MORE_BINDING + self.arena_windows.saturating_sub(1)).contains(&binding))
                || (binding == vk_shader::VK_ABORT_BINDING && with_abort)
                || (binding == vk_shader::VK_LOCKS_BINDING && with_locks)
                || (binding == vk_shader::VK_WORKGROUP_BINDING && self.with_workgroup)
                || consts.iter().any(|(b, _)| *b == binding)
        };
        // (The draws' groups leave the compute stage out; the pass is the compute stage.)
        let desc = gpu::BindGroupLayoutDesc {
            entries: self.desc.entries.iter().filter(|b| keeps(b.binding)).map(|b| gpu::BindGroupLayoutEntry { visibility: gpu::shader_stage::COMPUTE, ..b.clone() }).collect(),
        };
        let layout_id = dev.intern_group(&desc, &entries);
        let bgl = dev.cache.bind_group_layout(&dev.adapter, &desc);
        GroupSpec {
            group: self.group,
            bgl,
            desc,
            layout_id,
            entries,
            with_state: self.with_state,
            with_arena,
            arena_windows: self.arena_windows,
            arena_writable: self.arena_writable,
            with_abort,
            with_locks,
            with_workgroup: self.with_workgroup,
            consts,
            with_ms: false,
            with_count: false,
            state_bytes: self.state_bytes,
            draw_bytes: self.draw_bytes,
            dst: Vec::new(),
            rate: None,
            density: None,
        }
    }
}

/// The groups a compute pass that runs the shader of the stage `map` was made for uses, out of the groups `groups` of the
/// pipeline (the pass has the same group numbers: see [`GroupSpec::restricted`]). A pipeline whose stages run as passes of
/// their own (vertex pulling, tessellation, geometry) has each pass bind just the descriptors of its own stage, so
/// that the bindings of one stage do not count against the limits of the pass of another.
pub fn stage_groups(dev: &Device, groups: &[GroupSpec], map: &vk_shader::BindingMap) -> Arc<Vec<GroupSpec>> {
    let used: HashSet<(u32, u32, u32)> = map.entries.iter().map(|e| (e.set, e.binding, e.element)).collect();
    Arc::new(groups.iter().map(|g| g.restricted(dev, map, &used)).collect())
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct BgKey {
    /// The id and version of each descriptor set the group is made of.
    pub sets: Vec<(u64, u64)>,
    pub layout_id: u64,
    pub arena: u32,
    /// The GPU buffer of the device address arena (0: none).
    pub bda: u32,
    /// The GPU buffer of the records of multisampled fragments (0: none).
    pub ms: u32,
    /// The binding and GPU buffer of each constant pool.
    pub consts: Vec<(u32, u32)>,
}

pub struct CachedBindGroup {
    pub group: BindGroupId,
}

/// What names a group made of other buffers and views than the descriptors' own: the group's key and those buffers and views, by the
/// descriptor they replace.
type ScopedKey = (BgKey, Vec<((u32, u32, u32), (BufferId, u64))>, Vec<((u32, u32, u32), TextureViewId)>);

/// The groups of the commands recorded since the stream last released its retired resources, that are made of buffers and views of
/// those commands (the copies of the attachments a draw reads, the image of a shading rate): a draw that is cut into many (one for
/// each sample and each step of a stencil export) binds the same ones every time. The buffers and views are released with the
/// groups, so they are not named by another object while the groups are used.
#[derive(Default)]
pub struct ScopedGroups {
    epoch: u64,
    groups: FxHashMap<ScopedKey, BindGroupId>,
}

impl ScopedGroups {
    /// The group for `key`, when the stream still holds what it was made of (`epoch`: `CommandStream::retire_epoch`).
    fn get(&mut self, epoch: u64, key: &ScopedKey) -> Option<BindGroupId> {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.groups.clear();
        }
        self.groups.get(key).copied()
    }

    fn put(&mut self, key: ScopedKey, group: BindGroupId) {
        self.groups.insert(key, group);
    }
}

/// `map` as the list of its entries, in the order of their keys.
fn sorted<V: Copy>(map: &FxHashMap<(u32, u32, u32), V>) -> Vec<((u32, u32, u32), V)> {
    let mut v: Vec<_> = map.iter().map(|(k, v)| (*k, *v)).collect();
    v.sort_unstable_by_key(|e| e.0);
    v
}

/// The bytes of a push constant / state slot with `records` sampler state records and the push constant banks 1 to `push_banks`
/// (`VK_NV_push_constant_bank`) after them.
pub fn state_buffer_bytes(records: usize, push_banks: u32) -> u64 {
    let used = if push_banks == 0 {
        vk_shader::STATE_BYTES as u64 + vk_shader::SAMPLER_STATE_BYTES as u64 * records as u64
    } else {
        vk_shader::push_bank_offset(records as u32, push_banks) as u64 + vk_shader::PUSH_CONSTANT_BYTES as u64
    };
    used.div_ceil(crate::exec::STATE_SLOT) * crate::exec::STATE_SLOT
}

/// The size a buffer descriptor binds.
pub fn bound_size(dev: &Device, buffer: &Buffer, offset: u64, range: u64, uniform: bool, min_size: u64) -> u64 {
    let limits = dev.adapter.limits();
    let avail = buffer.gpu_size().saturating_sub(offset);
    let want = if range == VK_WHOLE_SIZE { avail } else { range.min(avail) };
    let max = if uniform { limits.max_uniform_buffer_binding_size } else { limits.max_storage_buffer_binding_size };
    if uniform {
        // A uniform binding is padded to 16 bytes by the shader's block type (buffers have room for it: `gpu_size`).
        return want.min(max).max(16).next_multiple_of(16).min(avail.max(16)) & !3;
    }
    let n = want.min(max).max(4);
    // (The buffer has the room: `gpu_size` is a multiple of 16.)
    let n = if n < min_size && min_size <= avail { min_size } else { n };
    // A range that ends inside a word binds the whole word (the raw blocks of 8- and 16-bit members reach their last
    // elements through it); the buffer has the room.
    n.next_multiple_of(4).min(avail & !3).max(4)
}

/// The window `w` of a windowed storage binding that holds no part of the range: a buffer of zeros of its own (a writable binding is not
/// the same resource as another of the dispatch or draw).
fn null_window(dev: &Device, e: &GroupEntry, w: u32) -> BindGroupEntry {
    let unique = if e.writable { e.slot + w + 1 } else { 0 };
    BindGroupEntry { binding: e.slot + w, resource: BindingResource::Buffer { buffer: dev.null_buffer(16, unique), offset: 0, size: Some(16) } }
}

/// Whether a descriptor of type `ty` is what the pipeline's binding of kind `kind` reads.
fn holds_kind(kind: EntryKind, ty: VkDescriptorType) -> bool {
    match kind {
        EntryKind::UniformBuffer => matches!(ty, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER | VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC),
        EntryKind::StorageBuffer => matches!(ty, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC),
        EntryKind::Tensor => ty == VK_DESCRIPTOR_TYPE_TENSOR_ARM,
        // (The images the image processing operations read are sampled images that only they read.)
        EntryKind::SampledImage => matches!(ty, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE | VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM | VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM),
        EntryKind::CombinedImageSampler => ty == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        EntryKind::Sampler => ty == VK_DESCRIPTOR_TYPE_SAMPLER,
        EntryKind::StorageImage | EntryKind::BufferedStorageImage => ty == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        EntryKind::InputAttachment => ty == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
        EntryKind::UniformTexelBuffer => ty == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
        EntryKind::StorageTexelBuffer | EntryKind::BufferedTexelBuffer => ty == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
        EntryKind::Bindless => false,
    }
}

/// The most texels (of a level and its layers) of the dummy that stands for a view that does not fit its declaration.
const UNFIT_DUMMY_TEXELS: u64 = 4096 * 4096;

/// The residency record `words` of the view of a sparse resource, staged in the stream, as the entry of its `slot`.
fn residency_entry(stream: &mut CommandStream, slot: u32, words: &[u32]) -> BindGroupEntry {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let (buffer, offset) = stream.stage(&bytes, 256);
    BindGroupEntry { binding: slot, resource: BindingResource::Buffer { buffer, offset, size: Some(bytes.len() as u64) } }
}

/// The residency record of a storage block whose buffer has no sparse binding to ask about (every word of it is resident).
fn resident_entry(stream: &mut CommandStream, slot: u32) -> BindGroupEntry {
    residency_entry(stream, slot, &crate::sparse_bind::buffer_range_words(None, 0, 0))
}

/// The bind group for `spec` made of the descriptor `sets` (each with its set number; created and cached on first use);
/// `None` when a descriptor the pipeline needs is missing.
///
/// `replaced` binds other buffers (the whole range, with that size) in place of the buffer descriptors it names by
/// `(set, binding, element)`, and `views` other texture views in place of the image descriptors it names; such a group is
/// not cached for good: it is made for the commands recorded before the stream next releases its retired resources, and `scoped`
/// holds it for them.
/// Bind groups found in the device's cache, made anew, and made for one submission (`VK_TWILIGHT_EXEC_TIMES`).
/// Bind groups the device's cache let go of (released once the commands recorded so far are submitted): what holds one beyond
/// the cache, a draw template, holds it no longer once this moved.
pub(crate) static GROUP_EVICTIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static GROUPS_CACHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static GROUPS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static GROUPS_SCOPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn bind_group(
    dev: &Device,
    stream: &mut CommandStream,
    spec: &GroupSpec,
    sets: &[(u32, &Arc<DescriptorSet>)],
    state: BufferId,
    replaced: &FxHashMap<(u32, u32, u32), (BufferId, u64)>,
    views: &FxHashMap<(u32, u32, u32), TextureViewId>,
    scoped: &mut ScopedGroups,
) -> Option<BindGroupId> {
    let set_of = |number: u32| sets.iter().find(|(n, _)| *n == number).map(|(_, s)| *s);
    let versions: Vec<(u64, u64)> = sets.iter().map(|(_, s)| (s.id, lock(&s.data).version)).collect();
    // (The arena is made when a pipeline that uses it is first drawn, and again when the address space has grown.)
    let arena = if spec.with_arena { dev.bda_arena().map(|(b, _)| b) } else { None };
    let arena_more = if spec.with_arena { dev.bda_arena_windows() } else { Vec::new() };
    if spec.with_arena && arena.is_none() {
        return None;
    }
    let ms = spec.with_ms.then(|| dev.prepare_ms_cache(stream, 0));
    let key = BgKey { sets: versions, layout_id: spec.layout_id, arena: state.0, bda: arena.map_or(0, |b| b.0), ms: ms.map_or(0, |b| b.0), consts: spec.consts.iter().map(|(binding, b)| (*binding, b.0)).collect() };
    // An inline uniform block lives in the stream's staging memory: the group is for this submission only.
    let uses_stage = sets.iter().any(|(_, s)| s.layout.bindings.iter().any(|b| b.ty == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK));
    // (And so is one with the residency record of a sparse image's view: what is bound there changes without the descriptors.)
    let permanent = !uses_stage && !spec.entries.iter().any(|e| e.residency.is_some());
    let cacheable = permanent && replaced.is_empty() && views.is_empty();
    if cacheable {
        if let Some(c) = lock(&dev.bind_groups).get(&key) {
            GROUPS_CACHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(c.group);
        }
        GROUPS_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    } else {
        GROUPS_SCOPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let scoped_key: Option<ScopedKey> = (permanent && !cacheable).then(|| (key.clone(), sorted(replaced), sorted(views)));
    if let Some(k) = &scoped_key {
        if let Some(g) = scoped.get(stream.retire_epoch(), k) {
            return Some(g);
        }
    }
    let mut entries: Vec<BindGroupEntry> = Vec::new();
    // The textures the group binds to be sampled, with the levels and layers of the view: WebGPU cannot also bind one as a writable
    // storage texture in the same dispatch or draw (the levels and layers of a texture are used one by one, so views of others are no clash).
    let sampled_textures: Vec<(gpu::TextureId, std::ops::Range<u32>, std::ops::Range<u32>)> = spec
        .entries
        .iter()
        .filter(|e| matches!(e.kind, EntryKind::SampledImage | EntryKind::CombinedImageSampler))
        .filter_map(|e| {
            let set = set_of(e.set)?;
            let data = lock(&set.data);
            let (bi, lb) = set.layout.find(e.binding)?;
            // (A mutable element that holds another type of descriptor is not sampled: its sampled declaration reads as null, below.)
            if lb.ty == VK_DESCRIPTOR_TYPE_MUTABLE_EXT && !holds_kind(e.kind, data.type_at(&set.layout, bi, e.element as usize)) {
                return None;
            }
            match data.slots.get(bi)?.get(e.element as usize)? {
                Descriptor::Image { view: Some(v), .. } => v.image.tex().map(|t| (t, v.base_mip..v.base_mip + v.mip_count, v.base_layer..v.base_layer + v.layer_count)),
                _ => None,
            }
        })
        .collect();
    // The mirrors of the storage texel buffers the group binds for writing (see the arm of the texel buffers below).
    let mut written_mirrors: Vec<TextureViewId> = Vec::new();
    if !spec.entries.is_empty() {
        for e in &spec.entries {
            if e.kind == EntryKind::Bindless {
                let (buffer, size) = *replaced.get(&(e.set, e.binding, e.element))?;
                entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::Buffer { buffer, offset: 0, size: Some(size) } });
                continue;
            }
            if e.pooled {
                // (The pool is bound once, for the first element of the array: none was mirrored when no element is bound to an image.)
                if !entries.iter().any(|x| x.binding == e.slot) {
                    let (buffer, size) = replaced.get(&(e.set, e.binding, 0)).copied().unwrap_or_else(|| (dev.null_buffer(16, e.slot + 1), 16));
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::Buffer { buffer, offset: 0, size: Some(size) } });
                }
                continue;
            }
            let set = set_of(e.set)?;
            let data = lock(&set.data);
            let (bi, lb) = set.layout.find(e.binding)?;
            let mut d = data.slots.get(bi)?.get(e.element as usize).unwrap_or(&Descriptor::None);
            // A mutable binding holds a descriptor of one type at a time; the shader declares the binding for each type
            // it may have, and the declarations of the other types read zeros.
            let mutable = lb.ty == VK_DESCRIPTOR_TYPE_MUTABLE_EXT;
            if mutable && !holds_kind(e.kind, data.type_at(&set.layout, bi, e.element as usize)) {
                d = &Descriptor::None;
            }
            // A view the shader's declaration of the image does not fit (another sample type, another storage format) reads
            // as a null descriptor: what the shader gets is undefined, but the rest of the submission still runs.
            let tmp;
            let mut unfit = false;
            // (The size and levels of such a view are what its dummy answers a query of the shader with.)
            let mut shape = [1, 1, 0, 1];
            if let Descriptor::Image { view: Some(v), sampler } = d {
                let image_kind = matches!(e.kind, EntryKind::SampledImage | EntryKind::StorageImage | EntryKind::InputAttachment | EntryKind::CombinedImageSampler);
                // (A storage image that the same group binds as a sampled image too, as the tensor aliasing tests declare one for every variant
                // while a variant only samples: it reads as null, since the shader cannot use it besides.)
                let (mips, layers) = (v.base_mip..v.base_mip + v.mip_count, v.base_layer..v.base_layer + v.layer_count);
                let overlap = |a: &std::ops::Range<u32>, b: &std::ops::Range<u32>| a.start < b.end && b.start < a.end;
                let clash = e.kind == EntryKind::StorageImage
                    && v.image.tex().is_some_and(|t| sampled_textures.iter().any(|(s, m, l)| *s == t && overlap(m, &mips) && overlap(l, &layers)));
                if image_kind && !views.contains_key(&(e.set, e.binding, e.element)) && (clash || spec.desc.entries.iter().find(|x| x.binding == e.slot).is_some_and(|x| !v.fits(x.ty))) {
                    diag(&format!("set {} binding {}: the image view does not fit the shader's declaration of it; it reads as a null descriptor", e.set, e.binding));
                    if v.image.samples == 1 {
                        let (w, h, depth) = v.image.mip_extent(v.base_mip);
                        let size = u64::from(w) * u64::from(h) * u64::from(depth.max(v.layer_count));
                        // (Not one that would take much memory to stand for: a dummy of the size of the view's first level.)
                        if size <= UNFIT_DUMMY_TEXELS {
                            shape = [w, h, if v.image.image_type == VK_IMAGE_TYPE_3D { depth } else { v.layer_count }, v.mip_count];
                        }
                    }
                    tmp = Descriptor::Image { view: None, sampler: sampler.clone() };
                    d = &tmp;
                    unfit = true;
                }
            }
            // A null descriptor (nullDescriptor) is a zeroed buffer or a 1x1 texture of the binding's type: it reads zeros.
            // So is one a partially bound binding was never given (or lies past a variable count), and so is any descriptor
            // that was never written: the application only has to give the ones the shader accesses, and the shader may
            // declare an array of which it uses a few elements.
            if dev.enabled.has_feature("nullDescriptor") || lb.may_be_unwritten() || mutable || unfit || matches!(d, Descriptor::None) {
                let buffer_kind = matches!(e.kind, EntryKind::UniformBuffer | EntryKind::StorageBuffer | EntryKind::Tensor | EntryKind::BufferedStorageImage | EntryKind::BufferedTexelBuffer);
                let null_buffer = buffer_kind && matches!(d, Descriptor::None | Descriptor::Image { view: None, .. });
                let null_image = matches!(e.kind, EntryKind::SampledImage | EntryKind::StorageImage | EntryKind::InputAttachment | EntryKind::CombinedImageSampler)
                    && matches!(d, Descriptor::None | Descriptor::Image { view: None, .. });
                let null_texel = matches!(e.kind, EntryKind::UniformTexelBuffer | EntryKind::StorageTexelBuffer) && matches!(d, Descriptor::None);
                // (Writable bindings of one dispatch or draw cannot be the same resource: each storage binding is given its own.)
                let unique = if matches!(e.kind, EntryKind::StorageBuffer | EntryKind::Tensor | EntryKind::StorageImage | EntryKind::StorageTexelBuffer | EntryKind::BufferedStorageImage | EntryKind::BufferedTexelBuffer) { e.slot + 1 } else { 0 };
                let null_sampler = e.kind == EntryKind::Sampler && matches!(d, Descriptor::None | Descriptor::Image { sampler: None, .. });
                if null_sampler {
                    let comparison = matches!(spec.desc.entries.iter().find(|x| x.binding == e.slot)?.ty, gpu::BindingType::Sampler(gpu::SamplerBindingType::Comparison));
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::Sampler(dev.null_sampler(comparison)) });
                    continue;
                }
                if null_buffer {
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::Buffer { buffer: dev.null_buffer(e.min_size, unique), offset: 0, size: Some(e.min_size.max(16)) } });
                    // (Every window of a windowed one is null too.)
                    for w in 1..e.windows {
                        entries.push(null_window(dev, e, w));
                    }
                    // (No words in its range: none is read.)
                    if let Some(slot) = e.residency {
                        entries.push(resident_entry(stream, slot));
                    }
                    continue;
                }
                if null_image || null_texel {
                    let ty = spec.desc.entries.iter().find(|x| x.binding == e.slot)?.ty;
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::TextureView(dev.null_view_shaped(ty, unique, shape)?) });
                    if let Some(slot) = e.cube_faces {
                        let ty = spec.desc.entries.iter().find(|x| x.binding == slot)?.ty;
                        entries.push(BindGroupEntry { binding: slot, resource: BindingResource::TextureView(dev.null_view(ty, unique)?) });
                    }
                    // (No levels in its record: every texel is resident.)
                    if let Some(slot) = e.residency {
                        entries.push(BindGroupEntry { binding: slot, resource: BindingResource::Buffer { buffer: dev.null_buffer(256, 0), offset: 0, size: Some(32) } });
                    }
                    if e.kind == EntryKind::CombinedImageSampler {
                        let own = match d {
                            Descriptor::Image { sampler, .. } => sampler.as_ref().or(lb.immutable_samplers.get(e.element as usize)),
                            _ => lb.immutable_samplers.get(e.element as usize),
                        };
                        if let Some(slot) = e.sampler_slot {
                            let gpu = match own {
                                Some(s) => s.gpu_for(sampler_binding_type(spec, slot, e.nonfiltering)),
                                None => dev.null_sampler(false),
                            };
                            entries.push(BindGroupEntry { binding: slot, resource: BindingResource::Sampler(gpu) });
                        }
                    }
                    continue;
                }
            }
            match (e.kind, d) {
                (EntryKind::UniformBuffer | EntryKind::StorageBuffer, Descriptor::Buffer { .. }) if replaced.contains_key(&(e.set, e.binding, e.element)) => {
                    let (buffer, size) = replaced[&(e.set, e.binding, e.element)];
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::Buffer { buffer, offset: 0, size: Some(size) } });
                    // (A copy is one binding: the other windows of a windowed one are null.)
                    for w in 1..e.windows {
                        entries.push(null_window(dev, e, w));
                    }
                    if let Some(slot) = e.residency {
                        entries.push(resident_entry(stream, slot));
                    }
                }
                (EntryKind::BufferedStorageImage, Descriptor::Image { .. }) => {
                    let (buffer, size) = *replaced.get(&(e.set, e.binding, e.element))?;
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::Buffer { buffer, offset: 0, size: Some(size) } });
                    if let (Some(slot), Descriptor::Image { view: Some(v), .. }) = (e.residency, d) {
                        entries.push(residency_entry(stream, slot, &v.residency_words()));
                    }
                }
                (EntryKind::Tensor, Descriptor::Tensor(v)) => {
                    let buffer = v.tensor.buffer().gpu()?;
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::Buffer { buffer, offset: 0, size: Some(v.tensor.buffer().gpu_size()) } });
                }
                (EntryKind::BufferedTexelBuffer, Descriptor::TexelBuffer(v)) => {
                    v.buffer.gpu()?;
                    let size = (v.texels as u64 * v.info.texel_bytes as u64).max(4).next_multiple_of(4);
                    let (buffer, offset) = match v.buffer.locate(v.offset, size) {
                        Some(part) => part,
                        None => (v.buffer.proxy_of(v.offset, size)?.gpu()?, 0),
                    };
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::Buffer { buffer, offset, size: Some(size) } });
                }
                (EntryKind::UniformBuffer, Descriptor::Inline(block)) => {
                    // Uniform bindings are at least 16 bytes.
                    let mut bytes = block.clone();
                    bytes.resize(bytes.len().next_multiple_of(16).max(16), 0);
                    let (buffer, offset) = stream.stage(&bytes, 256);
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::Buffer { buffer, offset, size: Some(bytes.len() as u64) } });
                }
                // A storage buffer of a pipeline with 64-bit indexing: its range is bound as the windows that hold it (see `crate::windows`;
                // the descriptor's state record says where it starts in the first, `Exec::window_record`).
                (EntryKind::StorageBuffer, Descriptor::Buffer { buffer, offset, range }) if e.windows > 0 => {
                    buffer.gpu()?;
                    let avail = buffer.gpu_size().saturating_sub(*offset) & !3;
                    let want = if *range == VK_WHOLE_SIZE { avail } else { range.next_multiple_of(4).min(avail) };
                    let (plan, _) = dev.windows.cover(*offset, want, e.windows);
                    for w in 0..e.windows {
                        if w < plan.count {
                            let b = dev.windows.window(&plan, w);
                            let gpu = buffer.segment_gpu(b.segment)?;
                            entries.push(BindGroupEntry { binding: e.slot + w, resource: BindingResource::Buffer { buffer: gpu, offset: b.offset, size: Some(b.size) } });
                        } else {
                            entries.push(null_window(dev, e, w));
                        }
                    }
                }
                (EntryKind::UniformBuffer | EntryKind::StorageBuffer, Descriptor::Buffer { buffer, offset, range }) => {
                    buffer.gpu()?;
                    let size = bound_size(dev, buffer, *offset, *range, e.kind == EntryKind::UniformBuffer, e.min_size);
                    // (The part of a buffer of several WebGPU buffers that holds the range, or the stand-in for a range two of them hold, see
                    // `Exec::sync_segment_ranges`.)
                    let (gpu, at) = match buffer.locate(*offset, size) {
                        Some(part) => part,
                        None => (buffer.proxy_of(*offset, size)?.gpu()?, 0),
                    };
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::Buffer { buffer: gpu, offset: at, size: Some(size) } });
                    // The words of the range that memory is bound to (a dynamic offset moves the range: the words are those of the
                    // offset the descriptor states).
                    if let Some(slot) = e.residency {
                        let segs = (buffer.sparse && buffer.has_unbound_parts()).then(|| buffer.sparse_segs().clone());
                        entries.push(residency_entry(stream, slot, &crate::sparse_bind::buffer_range_words(segs.as_deref(), *offset, size)));
                    }
                }
                (EntryKind::SampledImage | EntryKind::StorageImage | EntryKind::InputAttachment, Descriptor::Image { view: Some(v), .. }) => {
                    let wanted = declared_dimension(spec, e.slot);
                    let gpu = views.get(&(e.set, e.binding, e.element)).copied().or_else(|| match e.kind {
                        EntryKind::StorageImage => v.storage_for(wanted),
                        _ if e.faces => v.sampled_faces(),
                        _ => v.sampled_for(wanted),
                    })?;
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::TextureView(gpu) });
                    if let Some(slot) = e.cube_faces {
                        entries.push(BindGroupEntry { binding: slot, resource: BindingResource::TextureView(v.sampled_faces()?) });
                    }
                    if let Some(slot) = e.residency {
                        entries.push(residency_entry(stream, slot, &v.residency_words()));
                    }
                }
                (EntryKind::CombinedImageSampler, Descriptor::Image { view: Some(v), sampler }) => {
                    let wanted = declared_dimension(spec, e.slot);
                    let gpu = views.get(&(e.set, e.binding, e.element)).copied().or_else(|| if e.faces { v.sampled_faces() } else { v.sampled_for(wanted) })?;
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::TextureView(gpu) });
                    if let Some(slot) = e.cube_faces {
                        entries.push(BindGroupEntry { binding: slot, resource: BindingResource::TextureView(v.sampled_faces()?) });
                    }
                    if let Some(slot) = e.residency {
                        entries.push(residency_entry(stream, slot, &v.residency_words()));
                    }
                    // The planes after the first, next to the first.
                    if let Some((_, slots)) = &e.ycbcr {
                        for (plane, &slot) in v.planes.iter().skip(1).zip(slots) {
                            entries.push(BindGroupEntry { binding: slot, resource: BindingResource::TextureView(plane.sampled()?) });
                        }
                    }
                    // (An integer texture has no sampler when the stages have too many: see `PoolPlan`.)
                    if let Some(slot) = e.sampler_slot {
                        let s = sampler.as_ref().or(lb.immutable_samplers.get(e.element as usize))?;
                        let gpu = s.gpu_for(sampler_binding_type(spec, slot, e.nonfiltering));
                        entries.push(BindGroupEntry { binding: slot, resource: BindingResource::Sampler(gpu) });
                    }
                }
                (EntryKind::Sampler, Descriptor::Image { sampler: Some(s), .. }) => {
                    let gpu = s.gpu_for(sampler_binding_type(spec, e.slot, e.nonfiltering));
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::Sampler(gpu) });
                }
                (EntryKind::UniformTexelBuffer | EntryKind::StorageTexelBuffer, Descriptor::TexelBuffer(v)) => {
                    let mut gpu = v.gpu_view()?;
                    // (WebGPU binds a writable storage texture once in a group. A buffer view that more than one descriptor of the
                    // group holds, as the descriptors an application fills with one resource it never accesses, is bound at the
                    // first; the others read zeros. A shader that reaches the same texels through two descriptors it writes is
                    // the one that cannot be served.)
                    if e.kind == EntryKind::StorageTexelBuffer && e.writable {
                        if written_mirrors.contains(&gpu) {
                            diag(&format!("set {} binding {} element {}: the buffer view is written through another descriptor of the group; this one reads as a null descriptor", e.set, e.binding, e.element));
                            let ty = spec.desc.entries.iter().find(|x| x.binding == e.slot)?.ty;
                            gpu = dev.null_view(ty, e.slot + 1)?;
                        } else {
                            written_mirrors.push(gpu);
                        }
                    }
                    entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::TextureView(gpu) });
                    if let Some(slot) = e.residency {
                        entries.push(residency_entry(stream, slot, &v.residency_words()));
                    }
                }
                _ => return None,
            }
        }
    }
    for e in &spec.dst {
        let ty = spec.desc.entries.iter().find(|x| x.binding == e.slot)?.ty;
        let view = match views.get(&(DST_SET, e.slot, 0)) {
            Some(v) => *v,
            None => dev.null_view(ty, 0)?,
        };
        entries.push(BindGroupEntry { binding: e.slot, resource: BindingResource::TextureView(view) });
    }
    for slot in spec.rate.into_iter().chain(spec.density) {
        let ty = spec.desc.entries.iter().find(|x| x.binding == slot)?.ty;
        let view = match views.get(&(RATE_SET, slot, 0)) {
            Some(v) => *v,
            None => dev.null_view(ty, 0)?,
        };
        entries.push(BindGroupEntry { binding: slot, resource: BindingResource::TextureView(view) });
    }
    if let Some(buffer) = arena {
        entries.push(BindGroupEntry { binding: vk_shader::VK_ARENA_BINDING, resource: BindingResource::Buffer { buffer, offset: 0, size: None } });
        for n in 1..spec.arena_windows {
            let buffer = *arena_more.get(n as usize)?;
            entries.push(BindGroupEntry { binding: vk_shader::VK_ARENA_MORE_BINDING + n - 1, resource: BindingResource::Buffer { buffer, offset: 0, size: None } });
        }
    }
    if let Some(buffer) = ms {
        entries.push(BindGroupEntry { binding: vk_shader::VK_MS_BINDING, resource: BindingResource::Buffer { buffer, offset: 0, size: None } });
    }
    if spec.with_count {
        entries.push(BindGroupEntry { binding: vk_shader::VK_COUNT_BINDING, resource: BindingResource::Buffer { buffer: dev.invocation_counter(), offset: 0, size: None } });
    }
    if spec.with_abort {
        entries.push(BindGroupEntry { binding: vk_shader::VK_ABORT_BINDING, resource: BindingResource::Buffer { buffer: dev.abort_buffer(), offset: 0, size: None } });
    }
    if spec.with_workgroup {
        entries.push(BindGroupEntry { binding: vk_shader::VK_WORKGROUP_BINDING, resource: BindingResource::Buffer { buffer: dev.workgroup_buffer(), offset: 0, size: None } });
    }
    if spec.with_locks {
        entries.push(BindGroupEntry { binding: vk_shader::VK_LOCKS_BINDING, resource: BindingResource::Buffer { buffer: dev.lock_buffer(), offset: 0, size: None } });
    }
    for &(binding, buffer) in &spec.consts {
        entries.push(BindGroupEntry { binding, resource: BindingResource::Buffer { buffer, offset: 0, size: None } });
    }
    if spec.with_state {
        entries.push(BindGroupEntry {
            binding: VK_STATE_BINDING,
            resource: BindingResource::Buffer { buffer: state, offset: 0, size: Some(spec.state_bytes) },
        });
        // (The draw block is in the same buffer as the record: see `Exec::place_state`.)
        if spec.draw_bytes > 0 {
            entries.push(BindGroupEntry {
                binding: vk_shader::VK_DRAW_BINDING,
                resource: BindingResource::Buffer { buffer: state, offset: 0, size: Some(spec.draw_bytes) },
            });
        }
    }
    entries.sort_by_key(|e| e.binding);
    let group = dev.adapter.create_bind_group(&BindGroupDesc { layout: spec.bgl.id(), entries });
    if !cacheable {
        stream.release_after_submit(Resource::BindGroup(group));
        if let Some(k) = scoped_key {
            scoped.put(k, group);
        }
        return Some(group);
    }
    let old = lock(&dev.bind_groups).insert(key, CachedBindGroup { group });
    if let Some(old) = old {
        GROUP_EVICTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        stream.release_after_submit(Resource::BindGroup(old.group));
    }
    Some(group)
}

/// The view dimension the shader declares the texture at `slot` of `spec` with.
/// The type of the sampler binding at `slot` of the group's layout (what a variant made it, `nonfiltering`, when the layout
/// does not say).
fn sampler_binding_type(spec: &GroupSpec, slot: u32, nonfiltering: bool) -> Option<gpu::SamplerBindingType> {
    match spec.desc.entries.iter().find(|x| x.binding == slot).map(|x| x.ty) {
        Some(gpu::BindingType::Sampler(t)) => Some(t),
        _ if nonfiltering => Some(gpu::SamplerBindingType::NonFiltering),
        _ => None,
    }
}

fn declared_dimension(spec: &GroupSpec, slot: u32) -> Option<gpu::ViewDimension> {
    match spec.desc.entries.iter().find(|x| x.binding == slot)?.ty {
        gpu::BindingType::Texture { view_dimension, .. } | gpu::BindingType::StorageTexture { view_dimension, .. } => Some(view_dimension),
        _ => None,
    }
}

/// Whether pipelines keep the push constants and draw parameters in a draw block of their own (see `GroupSpec::draw_bytes`);
/// `VK_TWILIGHT_DRAW_BLOCK=0`: in the state record, as before (for comparisons).
pub fn draw_block_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VK_TWILIGHT_DRAW_BLOCK").is_none_or(|v| v != "0"))
}

/// The dynamic offsets of `spec`, in binding order (the state slot is appended by the caller): each dynamic entry takes
/// the offset its descriptor set was bound with for it. `bound` gives the layout and the offsets of a set by number.
pub fn dynamic_offsets<'a>(spec: &GroupSpec, bound: impl Fn(u32) -> Option<(&'a DescriptorSetLayout, &'a [u32])>) -> Vec<u32> {
    spec.entries
        .iter()
        .filter(|e| e.dynamic)
        .map(|e| {
            let (layout, supplied) = bound(e.set)?;
            supplied.get(layout.dynamic_index(e.binding, e.element)?).copied()
        })
        .map(|o| o.unwrap_or(0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::test_device;

    #[test]
    fn a_write_ignores_the_handles_its_type_does_not_use() {
        // SAFETY: plain data; the handles are not live and must not be looked at.
        let mut info: VkDescriptorImageInfo = unsafe { core::mem::zeroed() };
        info.sampler = VkSampler(1);
        info.imageView = VkImageView(0);
        for ty in [VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE] {
            assert!(matches!(descriptor_from_image_info(ty, &info, None), Descriptor::Image { view: None, sampler: None }), "{ty}");
        }
        // (A sampler descriptor has no view: the one in the write is not read.)
        info.sampler = VkSampler(0);
        info.imageView = VkImageView(1);
        assert!(matches!(descriptor_from_image_info(VK_DESCRIPTOR_TYPE_SAMPLER, &info, None), Descriptor::Image { view: None, sampler: None }));
    }

    fn layout_with(dev: &Device, bindings: &[(u32, VkDescriptorType, u32)]) -> Arc<DescriptorSetLayout> {
        let b: Vec<VkDescriptorSetLayoutBinding> = bindings
            .iter()
            .map(|&(binding, ty, count)| VkDescriptorSetLayoutBinding {
                binding,
                descriptorType: ty,
                descriptorCount: count,
                stageFlags: VK_SHADER_STAGE_ALL,
                pImmutableSamplers: core::ptr::null(),
            })
            .collect();
        let mut ci: VkDescriptorSetLayoutCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        ci.bindingCount = b.len() as u32;
        ci.pBindings = b.as_ptr();
        // SAFETY: `b` outlives the call.
        unsafe { DescriptorSetLayout::from_create_info(dev, &ci).unwrap() }
    }

    fn spec(dev: &Device, set: u32, used: bool) -> GroupSpec {
        let desc = gpu::BindGroupLayoutDesc { entries: Vec::new() };
        let bgl = dev.cache.bind_group_layout(&dev.adapter, &desc);
        let entries = if used { vec![GroupEntry {
            set,
            binding: 0,
            element: 0,
            slot: 0,
            sampler_slot: None,
            kind: EntryKind::StorageBuffer,
            dynamic: false,
            writable: false,
            float_sampled: false,
            nonfiltering: false,
            faces: false,
            sample_array: false,
            pooled: false,
            min_size: 0,
            ycbcr: None,
            cube_faces: None,
            residency: None,
            windows: 0,
        }] } else { Vec::new() };
        let layout_id = dev.intern_group(&desc, &entries);
        GroupSpec { arena_windows: 1, with_workgroup: false, group: set, bgl, desc, layout_id, entries, with_state: false, with_arena: false, arena_writable: false, with_abort: false, with_locks: false, consts: Vec::new(), with_ms: false, with_count: false, state_bytes: 0, draw_bytes: 0, dst: Vec::new(), rate: None, density: None }
    }

    #[test]
    fn a_pass_takes_the_first_group_without_descriptors_else_one_more() {
        let dev = test_device();
        let specs: Vec<GroupSpec> = [true, false, false, true].iter().enumerate().map(|(i, &u)| spec(&dev, i as u32, u)).collect();
        assert_eq!(extra_group_index(&specs), 1);
        assert_eq!(extra_group_index(&specs[..1]), 1);
        assert_eq!(extra_group_index(&specs[3..]), 1);
        assert_eq!(extra_group_index(&specs[1..2]), 0);
        let extra = dev.cache.bind_group_layout(&dev.adapter, &gpu::BindGroupLayoutDesc { entries: Vec::new() });
        assert_eq!(pass_layouts(&specs, 1, &extra).len(), 4);
        assert_eq!(pass_layouts(&specs[..1], 1, &extra).len(), 2);
    }

    #[test]
    fn the_pass_of_a_stage_binds_only_the_descriptors_the_stage_names() {
        use gpu::{shader_stage, BindGroupLayoutEntry, BindingType, BufferBindingType, StorageTextureAccess, TextureFormat, ViewDimension};
        let dev = test_device();
        // (The groups of a pipeline's draws: the compute stage is not among the stages they are visible to.)
        let storage = |binding| BindGroupLayoutEntry {
            binding,
            visibility: shader_stage::FRAGMENT,
            ty: BindingType::StorageTexture { access: StorageTextureAccess::WriteOnly, format: TextureFormat::Rgba8Unorm, view_dimension: ViewDimension::D2 },
        };
        let state = BindGroupLayoutEntry {
            binding: VK_STATE_BINDING,
            visibility: shader_stage::VERTEX | shader_stage::FRAGMENT,
            ty: BindingType::Buffer { ty: BufferBindingType::ReadOnlyStorage, has_dynamic_offset: true, min_binding_size: 0 },
        };
        // Two storage images (slots 0 and 1) and the state buffer in a group; the vertex stage names the first image, the geometry
        // stage the second.
        let mut full = spec(&dev, 0, true);
        full.entries.push(GroupEntry { binding: 1, slot: 1, kind: EntryKind::StorageImage, ..full.entries[0].clone() });
        full.desc = gpu::BindGroupLayoutDesc { entries: vec![storage(0), storage(1), state] };
        full.layout_id = dev.intern_group(&full.desc, &full.entries);
        full.with_state = true;
        let named = |binding| {
            let mut map = vk_shader::BindingMap::default();
            map.entries.push(vk_shader::BindingEntry { set: 0, binding, element: 0, group: 0, resource: binding, sampler: None, read_only: false, access: None, state: None, ycbcr: None, faces: None, residency: None, windows: 0 });
            map
        };
        let (vs, gs) = (stage_groups(&dev, std::slice::from_ref(&full), &named(0)), stage_groups(&dev, std::slice::from_ref(&full), &named(1)));
        let slots = |g: &GroupSpec| g.desc.entries.iter().map(|e| e.binding).collect::<Vec<_>>();
        assert_eq!(slots(&vs[0]), vec![0, VK_STATE_BINDING]);
        assert_eq!(slots(&gs[0]), vec![1, VK_STATE_BINDING]);
        // ... for the compute stage.
        assert!(vs[0].desc.entries.iter().all(|e| e.visibility == shader_stage::COMPUTE));
        assert_eq!((vs[0].entries.len(), vs[0].entries[0].binding), (1, 0));
        assert_eq!((gs[0].entries.len(), gs[0].entries[0].binding), (1, 1));
        // Each is a layout and a cache key of its own, and keeps the state buffer.
        assert!(vs[0].with_state && gs[0].with_state);
        assert_ne!(vs[0].layout_id, gs[0].layout_id);
        assert_ne!(vs[0].layout_id, full.layout_id);
        // A stage that names both has every descriptor of the group, and stages that name the same ones share the layout.
        let both = || {
            stage_groups(&dev, std::slice::from_ref(&full), &{
                let mut m = named(0);
                m.entries.extend(named(1).entries);
                m
            })
        };
        assert_eq!(slots(&both()[0]), slots(&full));
        assert_eq!(both()[0].entries.len(), full.entries.len());
        assert_eq!(both()[0].layout_id, both()[0].layout_id);
        assert_ne!(both()[0].layout_id, vs[0].layout_id);
    }

    #[test]
    fn groups_of_one_layout_filled_from_other_descriptors_have_other_ids() {
        let dev = test_device();
        let first = spec(&dev, 0, true);
        let mut second = spec(&dev, 0, true);
        second.entries[0].binding = 1;
        assert_eq!(first.layout_id, dev.intern_group(&first.desc, &first.entries));
        assert_ne!(first.layout_id, dev.intern_group(&second.desc, &second.entries));
    }

    #[test]
    fn layouts_sort_and_reject_duplicates() {
        let dev = test_device();
        let l = layout_with(&dev, &[(3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1), (1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4)]);
        assert_eq!(l.bindings.iter().map(|b| b.binding).collect::<Vec<_>>(), vec![1, 3]);
        assert_eq!(l.find(3).unwrap().0, 1);
        assert_eq!(l.count_of_type(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE), 4);
        let b = [
            VkDescriptorSetLayoutBinding { binding: 0, descriptorType: VK_DESCRIPTOR_TYPE_SAMPLER, descriptorCount: 1, stageFlags: 0, pImmutableSamplers: core::ptr::null() },
            VkDescriptorSetLayoutBinding { binding: 0, descriptorType: VK_DESCRIPTOR_TYPE_SAMPLER, descriptorCount: 1, stageFlags: 0, pImmutableSamplers: core::ptr::null() },
        ];
        let mut ci: VkDescriptorSetLayoutCreateInfo = unsafe { core::mem::zeroed() };
        ci.bindingCount = 2;
        ci.pBindings = b.as_ptr();
        // SAFETY: `b` outlives the call.
        assert!(unsafe { DescriptorSetLayout::from_create_info(&dev, &ci) }.is_err());
    }

    #[test]
    fn a_pool_made_to_be_overallocated_gives_more_sets_than_it_was_told() {
        let dev = test_device();
        let layout = layout_with(&dev, &[(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2)]);
        let sizes = [VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptorCount: 3 }];
        let pool_of = |flags, max_sets| {
            let mut ci: VkDescriptorPoolCreateInfo = unsafe { core::mem::zeroed() };
            ci.flags = flags;
            ci.maxSets = max_sets;
            ci.poolSizeCount = 1;
            ci.pPoolSizes = sizes.as_ptr();
            // SAFETY: `sizes` outlives the call.
            unsafe { DescriptorPool::from_create_info(&ci) }
        };
        // No more sets than `maxSets`, whatever the descriptors.
        let pool = pool_of(VK_DESCRIPTOR_POOL_CREATE_ALLOW_OVERALLOCATION_POOLS_BIT_NV, 2);
        for _ in 0..2 {
            pool.allocate(&dev, &layout, None).unwrap();
        }
        assert_eq!(pool.allocate(&dev, &layout, None).unwrap_err(), VK_ERROR_OUT_OF_POOL_MEMORY);
        let pool = pool_of(0, 1);
        pool.allocate(&dev, &layout, None).unwrap();
        assert_eq!(pool.allocate(&dev, &layout, None).unwrap_err(), VK_ERROR_OUT_OF_POOL_MEMORY);
        // More sets than `maxSets`.
        let pool = pool_of(VK_DESCRIPTOR_POOL_CREATE_ALLOW_OVERALLOCATION_SETS_BIT_NV, 1);
        for _ in 0..5 {
            pool.allocate(&dev, &layout, None).unwrap();
        }
        assert_eq!(pool.allocated(), 5);
    }

    #[test]
    fn pool_counts_sets() {
        let dev = test_device();
        let layout = layout_with(&dev, &[(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2)]);
        let sizes = [VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptorCount: 3 }];
        let mut ci: VkDescriptorPoolCreateInfo = unsafe { core::mem::zeroed() };
        ci.maxSets = 4;
        ci.poolSizeCount = 1;
        ci.pPoolSizes = sizes.as_ptr();
        // SAFETY: `sizes` outlives the call.
        let pool = unsafe { DescriptorPool::from_create_info(&ci) };
        let a = pool.allocate(&dev, &layout, None).unwrap();
        assert_eq!(pool.allocated(), 1);
        // (2 + 2 > 3 uniform buffers: the descriptors of the pool do not stop an allocation.)
        let c = pool.allocate(&dev, &layout, None).unwrap();
        assert_eq!(pool.allocated(), 2);
        pool.free(c);
        pool.free(a);
        assert_eq!(pool.allocated(), 0);
        let b = pool.allocate(&dev, &layout, None).unwrap();
        pool.reset();
        assert_eq!(pool.allocated(), 0);
        let _ = b;
        assert!(pool.allocate(&dev, &layout, None).is_ok());
    }

    #[test]
    fn a_mutable_descriptor_remembers_the_type_it_was_written_as() {
        let dev = test_device();
        let types = [VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER];
        let list = VkMutableDescriptorTypeListEXT { descriptorTypeCount: 2, pDescriptorTypes: types.as_ptr() };
        let mut info: VkMutableDescriptorTypeCreateInfoEXT = unsafe { core::mem::zeroed() };
        info.sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
        info.mutableDescriptorTypeListCount = 1;
        info.pMutableDescriptorTypeLists = &list;
        let b = [VkDescriptorSetLayoutBinding { binding: 3, descriptorType: VK_DESCRIPTOR_TYPE_MUTABLE_EXT, descriptorCount: 2, stageFlags: VK_SHADER_STAGE_ALL, pImmutableSamplers: core::ptr::null() }];
        let mut lci: VkDescriptorSetLayoutCreateInfo = unsafe { core::mem::zeroed() };
        lci.bindingCount = 1;
        lci.pBindings = b.as_ptr();
        lci.pNext = &info as *const _ as *const core::ffi::c_void;
        // SAFETY: the bindings and the list outlive the call.
        let layout = unsafe { DescriptorSetLayout::from_create_info(&dev, &lci).unwrap() };
        let (a, b) = (DescriptorSet::new(&dev, &layout), DescriptorSet::new(&dev, &layout));
        let ty = |s: &DescriptorSet, element| lock(&s.data).type_at(&s.layout, 0, element);
        assert_eq!(ty(&a, 0), 0);
        let info = VkDescriptorBufferInfo { buffer: VkBuffer(0), offset: 0, range: VK_WHOLE_SIZE };
        let mut w: VkWriteDescriptorSet = unsafe { core::mem::zeroed() };
        let (ha, hb) = (a.clone().into_vk(), b.clone().into_vk());
        w.dstSet = ha;
        w.dstBinding = 3;
        w.dstArrayElement = 1;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &info;
        // SAFETY: a live set and one buffer info.
        unsafe { update_sets(&[w], &[]) };
        assert_eq!((ty(&a, 0), ty(&a, 1)), (0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
        // A copy brings the type along.
        let mut c: VkCopyDescriptorSet = unsafe { core::mem::zeroed() };
        c.srcSet = ha;
        c.dstSet = hb;
        c.srcBinding = 3;
        c.dstBinding = 3;
        c.srcArrayElement = 1;
        c.dstArrayElement = 0;
        c.descriptorCount = 1;
        // SAFETY: live sets.
        unsafe { update_sets(&[], &[c]) };
        assert_eq!(ty(&b, 0), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        assert!(holds_kind(EntryKind::StorageBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
        assert!(!holds_kind(EntryKind::UniformBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
        assert!(!holds_kind(EntryKind::SampledImage, 0));
        // SAFETY: handles from `into_vk` above.
        unsafe {
            DescriptorSet::destroy_vk(ha);
            DescriptorSet::destroy_vk(hb);
        }
    }

    #[test]
    fn a_mutable_binding_is_taken_from_a_mutable_pool_size_that_lists_its_types() {
        let dev = test_device();
        let types = [VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER];
        let list = VkMutableDescriptorTypeListEXT { descriptorTypeCount: 2, pDescriptorTypes: types.as_ptr() };
        let mut info: VkMutableDescriptorTypeCreateInfoEXT = unsafe { core::mem::zeroed() };
        info.sType = VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT;
        info.mutableDescriptorTypeListCount = 1;
        info.pMutableDescriptorTypeLists = &list;
        let b = [VkDescriptorSetLayoutBinding { binding: 0, descriptorType: VK_DESCRIPTOR_TYPE_MUTABLE_EXT, descriptorCount: 2, stageFlags: VK_SHADER_STAGE_ALL, pImmutableSamplers: core::ptr::null() }];
        let mut lci: VkDescriptorSetLayoutCreateInfo = unsafe { core::mem::zeroed() };
        lci.bindingCount = 1;
        lci.pBindings = b.as_ptr();
        lci.pNext = &info as *const _ as *const core::ffi::c_void;
        // SAFETY: the bindings and the list outlive the call.
        let layout = unsafe { DescriptorSetLayout::from_create_info(&dev, &lci).unwrap() };
        assert_eq!(layout.bindings[0].mutable, types);
        assert!(crate::pipeline::compatible(&vk_shader::ResourceKind::UniformBuffer { size: 16 }, &layout.bindings[0]));
        assert!(!crate::pipeline::compatible(&vk_shader::ResourceKind::Sampler { comparison: false }, &layout.bindings[0]));
    }

    #[test]
    fn a_variable_count_binding_takes_the_count_a_set_is_allocated_with() {
        let dev = test_device();
        let flags = [VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT];
        let mut chain: VkDescriptorSetLayoutBindingFlagsCreateInfo = unsafe { core::mem::zeroed() };
        chain.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        chain.bindingCount = 1;
        chain.pBindingFlags = flags.as_ptr();
        let b = [VkDescriptorSetLayoutBinding { binding: 0, descriptorType: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptorCount: 4, stageFlags: VK_SHADER_STAGE_ALL, pImmutableSamplers: core::ptr::null() }];
        let mut lci: VkDescriptorSetLayoutCreateInfo = unsafe { core::mem::zeroed() };
        lci.bindingCount = 1;
        lci.pBindings = b.as_ptr();
        lci.pNext = &chain as *const _ as *const core::ffi::c_void;
        // SAFETY: the bindings and the flags outlive the call.
        let layout = unsafe { DescriptorSetLayout::from_create_info(&dev, &lci).unwrap() };
        assert_eq!(layout.bindings[0].flags, flags[0]);
        assert!(layout.bindings[0].may_be_unwritten());
        let sizes = [VkDescriptorPoolSize { r#type: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptorCount: 5 }];
        let mut pci: VkDescriptorPoolCreateInfo = unsafe { core::mem::zeroed() };
        pci.maxSets = 4;
        pci.poolSizeCount = 1;
        pci.pPoolSizes = sizes.as_ptr();
        // SAFETY: `sizes` outlives the call.
        let pool = unsafe { DescriptorPool::from_create_info(&pci) };
        let a = pool.allocate(&dev, &layout, Some(3)).unwrap();
        // SAFETY: a set the pool just made.
        assert_eq!(lock(&unsafe { DescriptorSet::from_vk(a) }.data).slots[0].len(), 3);
        // (3 + 3 > 5: the descriptors of the pool do not stop an allocation.)
        assert!(pool.allocate(&dev, &layout, Some(2)).is_ok());
        pool.free(a);
        // A count beyond the layout's is the layout's.
        let big = pool.allocate(&dev, &layout, Some(40)).unwrap();
        // SAFETY: as above.
        assert_eq!(lock(&unsafe { DescriptorSet::from_vk(big) }.data).slots[0].len(), 4);
        // Without a count the binding is empty (and costs the pool nothing).
        let empty = pool.allocate(&dev, &layout, None).unwrap();
        // SAFETY: as above.
        assert!(lock(&unsafe { DescriptorSet::from_vk(empty) }.data).slots[0].is_empty());
    }

    #[test]
    fn inline_uniform_blocks_are_bytes_written_by_offset_and_copied() {
        let dev = test_device();
        let layout = layout_with(&dev, &[(0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 16), (1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1)]);
        let (a, b) = (DescriptorSet::new(&dev, &layout), DescriptorSet::new(&dev, &layout));
        let bytes_of = |s: &DescriptorSet| match &lock(&s.data).slots[0][0] {
            Descriptor::Inline(v) => v.clone(),
            _ => panic!("not an inline block"),
        };
        assert_eq!(bytes_of(&a), vec![0; 16]);
        let (ha, hb) = (a.clone().into_vk(), b.clone().into_vk());
        let data = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let mut block: VkWriteDescriptorSetInlineUniformBlock = unsafe { core::mem::zeroed() };
        block.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
        block.dataSize = data.len() as u32;
        block.pData = data.as_ptr() as *const core::ffi::c_void;
        let mut w: VkWriteDescriptorSet = unsafe { core::mem::zeroed() };
        w.pNext = &block as *const _ as *const core::ffi::c_void;
        w.dstSet = ha;
        w.dstBinding = 0;
        w.dstArrayElement = 4;
        w.descriptorCount = data.len() as u32;
        w.descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        // SAFETY: live handles; the chained data outlives the call.
        unsafe { update_sets(&[w], &[]) };
        assert_eq!(bytes_of(&a), [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 0]);
        // A write past the end is cut, and byte copies are by offset too.
        write_inline(&a, 0, 14, &[9, 9, 9, 9]);
        assert_eq!(bytes_of(&a)[14..], [9, 9]);
        let mut c: VkCopyDescriptorSet = unsafe { core::mem::zeroed() };
        c.srcSet = ha;
        c.srcBinding = 0;
        c.srcArrayElement = 4;
        c.dstSet = hb;
        c.dstBinding = 0;
        c.dstArrayElement = 8;
        c.descriptorCount = 4;
        // SAFETY: live handles.
        unsafe { update_sets(&[], &[c]) };
        assert_eq!(bytes_of(&b)[8..12], [1, 2, 3, 4]);
        // SAFETY: handles from `into_vk` above.
        unsafe {
            DescriptorSet::destroy_vk(ha);
            DescriptorSet::destroy_vk(hb);
        }
    }

    #[test]
    fn writes_continue_into_the_next_binding() {
        let dev = test_device();
        let layout = layout_with(&dev, &[(0, VK_DESCRIPTOR_TYPE_SAMPLER, 2), (1, VK_DESCRIPTOR_TYPE_SAMPLER, 2)]);
        let set = DescriptorSet::new(&dev, &layout);
        let mut sci: VkSamplerCreateInfo = unsafe { core::mem::zeroed() };
        sci.maxLod = 1000.0;
        let s1 = Sampler::new(&dev, &sci);
        let h1 = s1.clone().into_vk();
        let infos = [VkDescriptorImageInfo { sampler: h1, imageView: VkImageView::NULL, imageLayout: 0 }; 3];
        let h = set.clone().into_vk();
        let mut w: VkWriteDescriptorSet = unsafe { core::mem::zeroed() };
        w.dstSet = h;
        w.dstBinding = 0;
        w.dstArrayElement = 1;
        w.descriptorCount = 3;
        w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        w.pImageInfo = infos.as_ptr();
        // SAFETY: live handles.
        unsafe { update_sets(&[w], &[]) };
        let d = lock(&set.data);
        let has = |b: usize, e: usize| matches!(d.slots[b][e], Descriptor::Image { sampler: Some(_), .. });
        assert!(!has(0, 0) && has(0, 1) && has(1, 0) && has(1, 1));
        assert_eq!(d.version, 2);
        drop(d);
        // copy binding 1 -> binding 0
        let mut c: VkCopyDescriptorSet = unsafe { core::mem::zeroed() };
        c.srcSet = h;
        c.srcBinding = 1;
        c.dstSet = h;
        c.dstBinding = 0;
        c.descriptorCount = 1;
        // SAFETY: live handles.
        unsafe { update_sets(&[], &[c]) };
        assert!(matches!(lock(&set.data).slots[0][0], Descriptor::Image { sampler: Some(_), .. }));
        // SAFETY: handles from `into_vk` above.
        unsafe {
            DescriptorSet::destroy_vk(h);
            Sampler::destroy_vk(h1);
        }
    }
}
