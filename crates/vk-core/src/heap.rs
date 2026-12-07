//! `VK_EXT_descriptor_heap`: descriptors written to a buffer (the heap) and shaders that find theirs through mappings.
//!
//! A descriptor is the 32 bytes of [`crate::descbuf`], whatever its type: the heap holds the numbers of the image views and samplers
//! that `vkWriteResourceDescriptorsEXT` and `vkWriteSamplerDescriptorsEXT` made from their create infos (kept alive by [`Objects`]), and
//! the addresses of buffers. A pipeline for a heap has no layout: its stages carry mappings, each telling where the descriptors of a
//! range of (set, binding) pairs of some kinds of resource are (a constant offset in a heap, an index in the push data, an address
//! the push data holds, the push data itself). [`Allocation`] gives every resource variable of the stages a binding of its own in
//! one set (two variables of a module may share a set and a binding if their kinds differ), and the layout of that set is
//! made from the shaders ([`HeapPlan`]). When a draw or a dispatch runs, the descriptors of the plan are read from the heaps
//! and the push data as they are then, and the set is what the descriptors name ([`fetch`]).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use vk_shader::{HeapVariable, ResourceKind};
use vk_types::*;

use crate::descbuf::{pack, DESCRIPTOR_SIZE};
use crate::descriptor::{DescriptorSetLayout, LayoutBinding};
use crate::device::Device;
use crate::pipeline::PipelineLayout;
use crate::resource::{ImageView, Sampler};
use crate::util::{diag, find, lock};

/// The bytes of push data (and of push constants: they are the same bytes here).
pub const PUSH_DATA_BYTES: u64 = vk_shader::PUSH_CONSTANT_BYTES as u64;
/// The largest range a descriptor made from an address names: a uniform buffer is not bound beyond what WebGPU binds.
const UNIFORM_RANGE: u64 = 65536;

/// A heap bound to a command buffer (`vkCmdBindResourceHeapEXT`, `vkCmdBindSamplerHeapEXT`): the buffer its address lies in, the
/// offset of the address in that buffer and the bytes of the heap.
#[derive(Clone)]
pub struct HeapBind {
    pub buffer: Arc<crate::resource::Buffer>,
    pub offset: u64,
    pub size: u64,
    /// The device address of the heap.
    pub address: u64,
}

// ---------------------------------------------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------------------------------------------

/// `VkPhysicalDeviceDescriptorHeapPropertiesEXT`.
pub fn properties(v: &mut VkPhysicalDeviceDescriptorHeapPropertiesEXT) {
    let size = DESCRIPTOR_SIZE;
    v.samplerHeapAlignment = 256;
    v.resourceHeapAlignment = 256;
    v.maxSamplerHeapSize = 1 << 24;
    v.maxResourceHeapSize = 1 << 30;
    // (Nothing of the heaps is the device's: a copy or a blit needs no descriptors, and an embedded sampler is made when the pipeline is.)
    v.minSamplerHeapReservedRange = 0;
    v.minSamplerHeapReservedRangeWithEmbedded = 0;
    v.minResourceHeapReservedRange = 0;
    v.samplerDescriptorSize = size;
    v.imageDescriptorSize = size;
    v.bufferDescriptorSize = size;
    v.samplerDescriptorAlignment = size;
    v.imageDescriptorAlignment = size;
    v.bufferDescriptorAlignment = size;
    v.maxPushDataSize = PUSH_DATA_BYTES;
    v.imageCaptureReplayOpaqueDataSize = crate::descbuf::CAPTURE_SIZE;
    v.maxDescriptorHeapEmbeddedSamplers = 4000;
    v.samplerYcbcrConversionCount = 3;
    v.sparseDescriptorHeaps = VK_TRUE;
    v.protectedDescriptorHeaps = VK_FALSE;
}

/// `vkGetPhysicalDeviceDescriptorSizeEXT`: the bytes a descriptor of the type `ty` takes.
pub fn descriptor_size(ty: VkDescriptorType) -> u64 {
    match ty {
        VK_DESCRIPTOR_TYPE_SAMPLER
        | VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
        | VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
        | VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
        | VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
        | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
        | VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
        | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        | VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT => DESCRIPTOR_SIZE,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Writing descriptors
// ---------------------------------------------------------------------------------------------------------------

/// The image views and samplers the heaps' descriptors name. The descriptors are bytes in the application's memory, so the objects
/// the create infos describe live as long as the device (a registry of weak references would find them gone).
#[derive(Default)]
pub struct Objects {
    views: Mutex<HashMap<String, Arc<ImageView>>>,
    samplers: Mutex<HashMap<String, Arc<Sampler>>>,
    /// The custom border colors registered by index (`vkRegisterCustomBorderColorEXT`).
    border_colors: Mutex<HashMap<u32, VkSamplerCustomBorderColorCreateInfoEXT>>,
    /// The identity a replayed image takes over from the one captured (`VkOpaqueCaptureDataCreateInfoEXT`), by the image's own id.
    captured: Mutex<HashMap<u64, u64>>,
}

/// A number that depends on nothing but `key` and `identity` (the descriptors of the same view of a replayed image are the same bytes).
/// The top bit tells it from the numbers objects are given in order.
fn stable_number(identity: u64, key: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ identity;
    for b in key.bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
    h | 1 << 63
}

/// The custom border colors a device holds at most (`maxCustomBorderColorSamplers`).
pub const MAX_BORDER_COLORS: u32 = 4000;

/// Brings an object table down to a size a test cannot outgrow when it is full (the descriptors written before name nothing then).
fn trim<T>(map: &mut HashMap<String, Arc<T>>) {
    if map.len() >= 1 << 16 {
        map.clear();
    }
}

/// What a conversion handle stands for, as a part of a cache key: the handle is the address of its object, which the conversion made
/// after it is destroyed can have again (the views and samplers of the two would be taken for one).
///
/// # Safety
/// `conversion` must be null or live.
unsafe fn conversion_key(conversion: VkSamplerYcbcrConversion) -> Option<String> {
    // SAFETY: per the contract above.
    (!conversion.is_null()).then(|| format!("{:?}", unsafe { crate::ycbcr::Conversion::from_vk(conversion) }))
}

impl Objects {
    /// The view the create info `ci` describes (the same view for the same create info).
    ///
    /// # Safety
    /// `ci` must be a valid create info whose image is live.
    unsafe fn view(&self, ci: &VkImageViewCreateInfo) -> Result<(Arc<ImageView>, u64), VkResult> {
        // SAFETY: a live image.
        let image = unsafe { crate::resource::Image::arc_from_vk(ci.image) };
        let mut plain = *ci;
        plain.pNext = std::ptr::null();
        plain.image = VkImage::NULL;
        // SAFETY: a valid chain.
        let (conversion, usage, min_lod, capture) = unsafe {
            (
                find::<VkSamplerYcbcrConversionInfo>(ci.pNext).and_then(|c| conversion_key(c.conversion)),
                find::<VkImageViewUsageCreateInfo>(ci.pNext).map(|u| u.usage),
                find::<VkImageViewMinLodCreateInfoEXT>(ci.pNext).map(|m| m.minLod.to_bits()),
                crate::descbuf::captured_id(ci.pNext),
            )
        };
        let state = format!("{plain:?}|{conversion:?}|{usage:?}|{min_lod:?}|{capture}");
        let number = stable_number(self.capture_id(image.id), &state);
        let key = format!("{}|{state}", image.id);
        if let Some(v) = lock(&self.views).get(&key) {
            return Ok((v.clone(), number));
        }
        let view = ImageView::new(&image, ci)?;
        let mut views = lock(&self.views);
        trim(&mut views);
        views.insert(key, view.clone());
        Ok((view, number))
    }

    /// The identity of the image `id` in its descriptors: the one it was captured with, or its own id.
    pub fn capture_id(&self, id: u64) -> u64 {
        lock(&self.captured).get(&id).copied().unwrap_or(id)
    }

    /// The image `id` replays the one captured as `captured`.
    pub fn set_capture(&self, id: u64, captured: u64) {
        lock(&self.captured).insert(id, captured);
    }

    /// The image `id` is destroyed: the views its descriptors made go with it.
    pub fn forget_image(&self, id: u64) {
        lock(&self.captured).remove(&id);
        let prefix = format!("{id}|");
        lock(&self.views).retain(|k, _| !k.starts_with(&prefix));
    }

    /// `vkRegisterCustomBorderColorEXT`: the index a color is registered under (`requested`: the one asked for).
    pub fn register_border_color(&self, color: &VkSamplerCustomBorderColorCreateInfoEXT, requested: Option<u32>) -> Result<u32, VkResult> {
        let mut colors = lock(&self.border_colors);
        let index = match requested {
            Some(i) if i < MAX_BORDER_COLORS && !colors.contains_key(&i) => i,
            Some(_) => return Err(VK_ERROR_NOT_PERMITTED),
            None => (0..MAX_BORDER_COLORS).find(|i| !colors.contains_key(i)).ok_or(VK_ERROR_TOO_MANY_OBJECTS)?,
        };
        let mut stored = *color;
        stored.pNext = std::ptr::null();
        colors.insert(index, stored);
        Ok(index)
    }

    pub fn unregister_border_color(&self, index: u32) {
        lock(&self.border_colors).remove(&index);
    }

    /// The sampler the create info `ci` describes (a custom border color given by its index is the one registered under it).
    ///
    /// # Safety
    /// `ci` must be a valid create info.
    pub unsafe fn sampler(&self, dev: &Arc<Device>, ci: &VkSamplerCreateInfo) -> (Arc<Sampler>, u64) {
        // SAFETY: a valid chain.
        let registered = unsafe { find::<VkSamplerCustomBorderColorIndexCreateInfoEXT>(ci.pNext) }.and_then(|i| lock(&self.border_colors).get(&i.index).copied());
        let mut with_color = *ci;
        let mut color = registered;
        if let Some(c) = color.as_mut() {
            c.pNext = ci.pNext;
            with_color.pNext = c as *const VkSamplerCustomBorderColorCreateInfoEXT as *const std::ffi::c_void;
        }
        let ci = &with_color;
        let mut plain = *ci;
        plain.pNext = std::ptr::null();
        // SAFETY: a valid chain.
        let (conversion, color, index, reduction, capture) = unsafe {
            (
                find::<VkSamplerYcbcrConversionInfo>(ci.pNext).and_then(|c| conversion_key(c.conversion)),
                find::<VkSamplerCustomBorderColorCreateInfoEXT>(ci.pNext).map(|c| format!("{c:?}")),
                find::<VkSamplerCustomBorderColorIndexCreateInfoEXT>(ci.pNext).map(|c| c.index),
                find::<VkSamplerReductionModeCreateInfo>(ci.pNext).map(|r| r.reductionMode),
                crate::descbuf::captured_id(ci.pNext),
            )
        };
        let key = format!("{plain:?}|{conversion:?}|{color:?}|{index:?}|{reduction:?}|{capture}");
        let number = stable_number(0, &key);
        if let Some(s) = lock(&self.samplers).get(&key) {
            return (s.clone(), number);
        }
        let sampler = Sampler::new(dev, ci);
        let mut samplers = lock(&self.samplers);
        trim(&mut samplers);
        samplers.insert(key, sampler.clone());
        (sampler, number)
    }
}

/// `info` written as a descriptor to `out` (the rest of `out` is zeroed). A null image or an empty address range is the null descriptor.
///
/// # Safety
/// `info` must be a valid `VkResourceDescriptorInfoEXT` whose data names live objects.
pub unsafe fn write_resource(dev: &Arc<Device>, info: &VkResourceDescriptorInfoEXT, out: &mut [u8]) -> Result<(), VkResult> {
    let ty = info.r#type;
    let tag = ty as u32 + 1;
    // SAFETY: the union member the type selects is the valid one.
    let fields = unsafe {
        match ty {
            VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE | VK_DESCRIPTOR_TYPE_STORAGE_IMAGE | VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT | VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER => {
                match info.data.pImage.as_ref().and_then(|i| i.pView.as_ref()) {
                    Some(ci) => {
                        let (view, number) = dev.heap_objects.view(ci)?;
                        (tag, 0, dev.desc_objects.view_number_as(&view, number), 0)
                    }
                    None => (0, 0, 0, 0),
                }
            }
            VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => match info.data.pTexelBuffer.as_ref() {
                Some(t) if t.addressRange.address != 0 => (tag, t.format as u32, t.addressRange.address, t.addressRange.size),
                _ => (0, 0, 0, 0),
            },
            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER => match info.data.pAddressRange.as_ref() {
                Some(a) if a.address != 0 => (tag, 0, a.address, a.size),
                _ => (0, 0, 0, 0),
            },
            _ => return Err(VK_ERROR_FEATURE_NOT_PRESENT),
        }
    };
    // (Only the descriptor's own bytes: the rest of the range is the application's.)
    let bytes = pack(fields);
    let n = out.len().min(bytes.len());
    out[..n].copy_from_slice(&bytes[..n]);
    Ok(())
}

/// The sampler descriptor of `ci` written to `out`.
///
/// # Safety
/// `ci` must be a valid create info.
pub unsafe fn write_sampler(dev: &Arc<Device>, ci: &VkSamplerCreateInfo, out: &mut [u8]) {
    // SAFETY: a valid create info.
    let (sampler, number) = unsafe { dev.heap_objects.sampler(dev, ci) };
    let bytes = pack((VK_DESCRIPTOR_TYPE_SAMPLER as u32 + 1, 0, 0, dev.desc_objects.sampler_number_as(&sampler, number)));
    let n = out.len().min(bytes.len());
    out[..n].copy_from_slice(&bytes[..n]);
}

// ---------------------------------------------------------------------------------------------------------------
// Mappings
// ---------------------------------------------------------------------------------------------------------------

/// Where the descriptors a mapping covers are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    /// At a fixed offset in a heap.
    ConstantOffset,
    /// At an offset in a heap with an index from the push data.
    PushIndex,
    /// At an offset in a heap with an index from memory the push data holds the address of.
    IndirectIndex,
    /// The same, one index for each descriptor of an array.
    IndirectIndexArray,
    /// A uniform block in the resource heap itself, at an offset that the push data holds.
    HeapData,
    /// A uniform block in the push data.
    PushData,
    /// A buffer at an address in the push data.
    PushAddress,
    /// A buffer at an address in memory the push data holds the address of.
    IndirectAddress,
}

/// A `VkDescriptorSetAndBindingMappingEXT` as a pipeline keeps it. The fields named like the ones of a source of the API hold those:
/// `offset` is `heapOffset` (the offset of the data in the push data, for `PushData`); the `sampler_*` fields are those of the
/// sampler heap, for the sampler a combined image sampler is given.
#[derive(Clone)]
pub struct Mapping {
    pub set: u32,
    pub first: u32,
    pub count: u32,
    pub mask: u32,
    pub kind: SourceKind,
    pub heap_offset: u32,
    pub push_offset: u32,
    /// The push constant bank the push data offsets are in (`VkPushConstantBankInfoNV` in the mapping's chain).
    pub push_bank: u32,
    pub address_offset: u32,
    pub index_stride: u32,
    pub array_stride: u32,
    pub embedded: Option<Arc<Sampler>>,
    /// The fields of the create info of the embedded sampler that a shader binary keeps (see [`encode_mappings`]).
    pub embedded_info: Option<[u32; SAMPLER_WORDS]>,
    pub combined_index: bool,
    pub sampler_heap_offset: u32,
    pub sampler_push_offset: u32,
    pub sampler_address_offset: u32,
    pub sampler_index_stride: u32,
    pub sampler_array_stride: u32,
}

impl Mapping {
    /// The mapping of the one binding `binding` to the descriptor at `heap_offset` of a heap.
    fn at_offset(binding: u32, mask: u32, heap_offset: u32) -> Mapping {
        Mapping {
            set: 0,
            first: binding,
            count: 1,
            mask,
            kind: SourceKind::ConstantOffset,
            heap_offset,
            push_offset: 0,
            push_bank: 0,
            address_offset: 0,
            index_stride: 0,
            array_stride: DESCRIPTOR_SIZE as u32,
            embedded: None,
            embedded_info: None,
            combined_index: false,
            sampler_heap_offset: 0,
            sampler_push_offset: 0,
            sampler_address_offset: 0,
            sampler_index_stride: 0,
            sampler_array_stride: 0,
        }
    }

    /// The mapping `m` of a stage, or `None` for a source that only a ray tracing shader can name.
    ///
    /// # Safety
    /// `m` must be a valid mapping; its embedded sampler create info, if any, is valid.
    pub unsafe fn from_vk(dev: &Arc<Device>, m: &VkDescriptorSetAndBindingMappingEXT) -> Option<Mapping> {
        let mut out = Mapping {
            set: m.descriptorSet,
            first: m.firstBinding,
            count: m.bindingCount,
            mask: m.resourceMask,
            kind: SourceKind::ConstantOffset,
            heap_offset: 0,
            push_offset: 0,
            push_bank: 0,
            address_offset: 0,
            index_stride: 0,
            array_stride: 0,
            embedded: None,
            embedded_info: None,
            combined_index: false,
            sampler_heap_offset: 0,
            sampler_push_offset: 0,
            sampler_address_offset: 0,
            sampler_index_stride: 0,
            sampler_array_stride: 0,
        };
        // SAFETY: the union member the source selects is the valid one.
        unsafe {
            out.push_bank = crate::util::push_bank(m.pNext);
            let d = &m.sourceData;
            match m.source {
                VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT => {
                    let c = &d.constantOffset;
                    out.heap_offset = c.heapOffset;
                    out.array_stride = c.heapArrayStride;
                    out.set_embedded(dev, c.pEmbeddedSampler);
                    out.sampler_heap_offset = c.samplerHeapOffset;
                    out.sampler_array_stride = c.samplerHeapArrayStride;
                }
                VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT => {
                    let c = &d.pushIndex;
                    out.kind = SourceKind::PushIndex;
                    out.heap_offset = c.heapOffset;
                    out.push_offset = c.pushOffset;
                    out.index_stride = c.heapIndexStride;
                    out.array_stride = c.heapArrayStride;
                    out.set_embedded(dev, c.pEmbeddedSampler);
                    out.combined_index = c.useCombinedImageSamplerIndex != 0;
                    out.sampler_heap_offset = c.samplerHeapOffset;
                    out.sampler_push_offset = c.samplerPushOffset;
                    out.sampler_index_stride = c.samplerHeapIndexStride;
                    out.sampler_array_stride = c.samplerHeapArrayStride;
                }
                VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_EXT => {
                    let c = &d.indirectIndex;
                    out.kind = SourceKind::IndirectIndex;
                    out.heap_offset = c.heapOffset;
                    out.push_offset = c.pushOffset;
                    out.address_offset = c.addressOffset;
                    out.index_stride = c.heapIndexStride;
                    out.array_stride = c.heapArrayStride;
                    out.set_embedded(dev, c.pEmbeddedSampler);
                    out.combined_index = c.useCombinedImageSamplerIndex != 0;
                    out.sampler_heap_offset = c.samplerHeapOffset;
                    out.sampler_push_offset = c.samplerPushOffset;
                    out.sampler_address_offset = c.samplerAddressOffset;
                    out.sampler_index_stride = c.samplerHeapIndexStride;
                    out.sampler_array_stride = c.samplerHeapArrayStride;
                }
                VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_ARRAY_EXT => {
                    let c = &d.indirectIndexArray;
                    out.kind = SourceKind::IndirectIndexArray;
                    out.heap_offset = c.heapOffset;
                    out.push_offset = c.pushOffset;
                    out.address_offset = c.addressOffset;
                    out.index_stride = c.heapIndexStride;
                    out.set_embedded(dev, c.pEmbeddedSampler);
                    out.combined_index = c.useCombinedImageSamplerIndex != 0;
                    out.sampler_heap_offset = c.samplerHeapOffset;
                    out.sampler_push_offset = c.samplerPushOffset;
                    out.sampler_address_offset = c.samplerAddressOffset;
                    out.sampler_index_stride = c.samplerHeapIndexStride;
                }
                VK_DESCRIPTOR_MAPPING_SOURCE_RESOURCE_HEAP_DATA_EXT => {
                    out.kind = SourceKind::HeapData;
                    out.heap_offset = d.heapData.heapOffset;
                    out.push_offset = d.heapData.pushOffset;
                }
                VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_DATA_EXT => {
                    out.kind = SourceKind::PushData;
                    out.push_offset = d.pushDataOffset;
                }
                VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT => {
                    out.kind = SourceKind::PushAddress;
                    out.push_offset = d.pushAddressOffset;
                }
                VK_DESCRIPTOR_MAPPING_SOURCE_INDIRECT_ADDRESS_EXT => {
                    out.kind = SourceKind::IndirectAddress;
                    out.push_offset = d.indirectAddress.pushOffset;
                    out.address_offset = d.indirectAddress.addressOffset;
                }
                _ => return None,
            }
        }
        Some(out)
    }

    /// The sampler to embed that `p` (null: none) describes.
    ///
    /// # Safety
    /// `p` must be null or a valid create info.
    unsafe fn set_embedded(&mut self, dev: &Arc<Device>, p: *const VkSamplerCreateInfo) {
        // SAFETY: null or valid.
        if let Some(ci) = unsafe { p.as_ref() } {
            // SAFETY: a valid create info.
            self.embedded = Some(unsafe { dev.heap_objects.sampler(dev, ci) }.0);
            self.embedded_info = Some(sampler_words(ci));
        }
    }

    /// Whether the mapping covers the variable `v`.
    fn covers(&self, v: &HeapVariable) -> bool {
        self.set == v.set && v.binding >= self.first && v.binding - self.first < self.count.max(1) && self.mask & v.class != 0
    }

    /// Whether every element of an array of descriptors of the class `class` is the same descriptor (an array stride of 0, in a
    /// source that does not read a stride of its own per element).
    fn repeats(&self, class: u32) -> bool {
        let indexed = matches!(self.kind, SourceKind::ConstantOffset | SourceKind::PushIndex | SourceKind::IndirectIndex);
        // (A combined image sampler's sampler is in the sampler heap, with a stride of its own, unless the mapping embeds it.)
        let combined = class == vk_shader::RESOURCE_COMBINED_SAMPLED_IMAGE && self.embedded.is_none() && self.sampler_array_stride != 0;
        indexed && self.array_stride == 0 && !combined
    }

    /// Whether the elements of an array of descriptors of the class `class` are found one after the other from the mapping's offset
    /// (an index and a stride each, not the same descriptor and not an index of their own).
    fn reads_array(&self, class: u32) -> bool {
        matches!(self.kind, SourceKind::ConstantOffset | SourceKind::PushIndex | SourceKind::IndirectIndex) && !self.repeats(class)
    }

    /// Whether two mappings are the same one (they then share the bindings they give variables).
    fn same(&self, other: &Mapping) -> bool {
        let embedded = match (&self.embedded, &other.embedded) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        embedded
            && (self.set, self.first, self.count, self.mask, self.kind, self.heap_offset, self.push_offset, self.address_offset, self.index_stride, self.array_stride)
                == (other.set, other.first, other.count, other.mask, other.kind, other.heap_offset, other.push_offset, other.address_offset, other.index_stride, other.array_stride)
            && (self.combined_index, self.sampler_heap_offset, self.sampler_push_offset, self.sampler_address_offset, self.sampler_index_stride, self.sampler_array_stride)
                == (other.combined_index, other.sampler_heap_offset, other.sampler_push_offset, other.sampler_address_offset, other.sampler_index_stride, other.sampler_array_stride)
    }
}

/// The words of the create info of a sampler that a shader binary keeps: the binary holds no `pNext` chain, so a sampler with
/// a custom border color, a reduction mode or a conversion is not restored as it was.
pub const SAMPLER_WORDS: usize = 16;

fn sampler_words(ci: &VkSamplerCreateInfo) -> [u32; SAMPLER_WORDS] {
    [
        ci.flags,
        ci.magFilter as u32,
        ci.minFilter as u32,
        ci.mipmapMode as u32,
        ci.addressModeU as u32,
        ci.addressModeV as u32,
        ci.addressModeW as u32,
        ci.mipLodBias.to_bits(),
        ci.anisotropyEnable,
        ci.maxAnisotropy.to_bits(),
        ci.compareEnable,
        ci.compareOp as u32,
        ci.minLod.to_bits(),
        ci.maxLod.to_bits(),
        ci.borderColor as u32,
        ci.unnormalizedCoordinates,
    ]
}

fn sampler_info_of(w: &[u32; SAMPLER_WORDS]) -> VkSamplerCreateInfo {
    // SAFETY: a plain-data struct that zero bytes are a valid value of.
    let mut ci: VkSamplerCreateInfo = unsafe { std::mem::zeroed() };
    ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    ci.flags = w[0];
    ci.magFilter = w[1] as _;
    ci.minFilter = w[2] as _;
    ci.mipmapMode = w[3] as _;
    ci.addressModeU = w[4] as _;
    ci.addressModeV = w[5] as _;
    ci.addressModeW = w[6] as _;
    ci.mipLodBias = f32::from_bits(w[7]);
    ci.anisotropyEnable = w[8];
    ci.maxAnisotropy = f32::from_bits(w[9]);
    ci.compareEnable = w[10];
    ci.compareOp = w[11] as _;
    ci.minLod = f32::from_bits(w[12]);
    ci.maxLod = f32::from_bits(w[13]);
    ci.borderColor = w[14] as _;
    ci.unnormalizedCoordinates = w[15];
    ci
}

impl SourceKind {
    const ALL: [SourceKind; 8] = [
        SourceKind::ConstantOffset,
        SourceKind::PushIndex,
        SourceKind::IndirectIndex,
        SourceKind::IndirectIndexArray,
        SourceKind::HeapData,
        SourceKind::PushData,
        SourceKind::PushAddress,
        SourceKind::IndirectAddress,
    ];

    fn code(self) -> u32 {
        Self::ALL.iter().position(|&k| k == self).unwrap_or(0) as u32
    }
}

/// The words of a mapping in a shader binary: its fields, whether it embeds a sampler and the sampler's words.
const MAPPING_WORDS: usize = 18 + SAMPLER_WORDS;

/// The mappings of a shader as words (the count, then each mapping) for its binary.
pub fn encode_mappings(maps: &[Arc<Mapping>]) -> Vec<u32> {
    let mut out = vec![maps.len() as u32];
    for m in maps {
        out.extend([
            m.set,
            m.first,
            m.count,
            m.mask,
            m.kind.code(),
            m.heap_offset,
            m.push_offset,
            m.address_offset,
            m.index_stride,
            m.array_stride,
            u32::from(m.combined_index),
            m.sampler_heap_offset,
            m.sampler_push_offset,
            m.sampler_address_offset,
            m.sampler_index_stride,
            m.sampler_array_stride,
            u32::from(m.embedded_info.is_some()),
            m.push_bank,
        ]);
        out.extend(m.embedded_info.unwrap_or([0; SAMPLER_WORDS]));
    }
    out
}

/// The mappings [`encode_mappings`] made (`None` for words that are not any).
pub fn decode_mappings(dev: &Arc<Device>, w: &[u32]) -> Option<Vec<Arc<Mapping>>> {
    let n = *w.first()? as usize;
    let body = w.get(1..)?;
    if n.checked_mul(MAPPING_WORDS)? != body.len() {
        return None;
    }
    body.chunks_exact(MAPPING_WORDS)
        .map(|c| {
            let embedded_info: Option<[u32; SAMPLER_WORDS]> = if c[16] != 0 { Some(c[18..].try_into().ok()?) } else { None };
            // SAFETY: a create info made here.
            let embedded = embedded_info.map(|i| unsafe { dev.heap_objects.sampler(dev, &sampler_info_of(&i)) }.0);
            Some(Arc::new(Mapping {
                set: c[0],
                first: c[1],
                count: c[2],
                mask: c[3],
                kind: *SourceKind::ALL.get(c[4] as usize)?,
                heap_offset: c[5],
                push_offset: c[6],
                push_bank: c[17],
                address_offset: c[7],
                index_stride: c[8],
                array_stride: c[9],
                embedded,
                embedded_info,
                combined_index: c[10] != 0,
                sampler_heap_offset: c[11],
                sampler_push_offset: c[12],
                sampler_address_offset: c[13],
                sampler_index_stride: c[14],
                sampler_array_stride: c[15],
            }))
        })
        .collect()
}

/// The mappings a stage create info carries (`VkShaderDescriptorSetAndBindingMappingInfoEXT` in its chain).
///
/// # Safety
/// `chain` must be the valid `pNext` chain of a stage create info.
pub unsafe fn stage_mappings(dev: &Arc<Device>, chain: *const std::ffi::c_void) -> Vec<Arc<Mapping>> {
    // SAFETY: a valid chain and `mappingCount` valid mappings.
    unsafe {
        match find::<VkShaderDescriptorSetAndBindingMappingInfoEXT>(chain) {
            Some(i) => crate::util::slice(i.pMappings, i.mappingCount).iter().filter_map(|m| Mapping::from_vk(dev, m)).map(Arc::new).collect(),
            None => Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------------------------------------------

/// A resource variable's place in the set of a plan.
pub struct HeapBinding {
    /// The binding number in the set of the plan.
    pub binding: u32,
    pub class: u32,
    /// The mapping's slot of the variable's first descriptor (`binding - first` of the mapping).
    pub slot_base: u32,
    pub mapping: Option<Arc<Mapping>>,
}

/// The most descriptors an unbounded array is given from the heap ([`array_extents`]).
pub const ARRAY_CAP: u32 = 256;

/// An unbounded array of descriptors (`OpTypeRuntimeArray`) of a module, whose mapping does not say how long it is: the bindings a
/// mapping spans are the elements of the array that the shader indexes (`bindingCount` is 1 for a mapping of one array in the
/// heap, whatever the length of the array), and the elements are as far as the heap holds descriptors.
pub struct OpenArray {
    /// The variable's set and binding in its module.
    pub set: u32,
    pub binding: u32,
    /// The binding of the variable in the set of the plan.
    pub plan_binding: u32,
    /// The elements the mapping's bindings give it (the least it has).
    pub span: u32,
    /// The elements it has before the descriptor of another mapping at a fixed offset, when its own is at one.
    pub limit: Option<u32>,
}

/// What a pipeline for a heap reads when a draw or a dispatch runs.
pub struct HeapPlan {
    pub id: u64,
    pub bindings: Vec<HeapBinding>,
    /// The arrays whose lengths the heaps give (empty for a plan made with their lengths: see [`Allocation::with_extents`]).
    pub open: Vec<OpenArray>,
}

impl HeapPlan {
    pub fn binding(&self, binding: u32) -> Option<&HeapBinding> {
        self.bindings.iter().find(|b| b.binding == binding)
    }
}

/// The bindings given to the variables of the stages of one pipeline.
#[derive(Default)]
pub struct Allocation {
    bindings: Vec<HeapBinding>,
    /// (mapping index in `mappings`, set, binding, class) to the binding.
    given: HashMap<(usize, u32, u32, u32), u32>,
    mappings: Vec<Arc<Mapping>>,
    /// Variables with no mapping, by (set, binding, class).
    unmapped: HashMap<(u32, u32, u32), u32>,
    /// The lengths `(set, binding, count)` given to unbounded arrays, instead of the bindings their mappings span.
    extents: Vec<(u32, u32, u32)>,
    open: Vec<OpenArray>,
}

impl Allocation {
    /// An allocation whose unbounded arrays are as long as `extents` (`(set, binding, count)`) say, where it has one for them.
    pub fn with_extents(extents: &[(u32, u32, u32)]) -> Allocation {
        Allocation { extents: extents.to_vec(), ..Allocation::default() }
    }

    /// The module `words` of a stage with the mappings `mappings`, its variables bound to the plan's set 0.
    pub fn retarget(&mut self, words: Arc<Vec<u32>>, mappings: &[Arc<Mapping>]) -> Arc<Vec<u32>> {
        // An unbounded array of descriptors is as long as the bindings its mapping spans from its own (the elements of an array are
        // the consecutive bindings of the mapping), or as long as it was given. The heaps hold the descriptors of a longer one, which
        // only a draw or a dispatch can read: those are kept as open (see [`OpenArray`]).
        let unbounded: std::cell::RefCell<Vec<(u32, u32, u32)>> = std::cell::RefCell::new(Vec::new());
        let extents = &self.extents;
        let words = match vk_shader::size_runtime_descriptor_arrays(&words, &|set, binding| {
            let m = mappings.iter().find(|m| m.set == set && binding >= m.first && binding - m.first < m.count.max(1))?;
            let span = m.first + m.count.max(1) - binding;
            match extents.iter().find(|e| e.0 == set && e.1 == binding) {
                Some(given) => Some(given.2.max(span)),
                None => {
                    unbounded.borrow_mut().push((set, binding, span));
                    Some(span)
                }
            }
        }) {
            Some(sized) => Arc::new(sized),
            None => words,
        };
        let unbounded = unbounded.into_inner();
        // An array whose elements are all the one descriptor is a single binding.
        let words = match vk_shader::collapse_descriptor_arrays(&words, &mut |v| mappings.iter().find(|m| m.covers(v)).is_some_and(|m| m.repeats(v.class))) {
            Some(collapsed) => Arc::new(collapsed),
            None => words,
        };
        // The mappings of this stage that equal one seen before are that one.
        let ids: Vec<usize> = mappings
            .iter()
            .map(|m| match self.mappings.iter().position(|x| x.same(m)) {
                Some(i) => i,
                None => {
                    self.mappings.push(m.clone());
                    self.mappings.len() - 1
                }
            })
            .collect();
        let bindings = &mut self.bindings;
        let given = &mut self.given;
        let unmapped = &mut self.unmapped;
        let open = &mut self.open;
        let all = &self.mappings;
        let moved = vk_shader::retarget_bindings(&words, &mut |v| {
            let (mapping, slot_base) = match mappings.iter().position(|m| m.covers(v)) {
                Some(i) => (Some(ids[i]), v.binding - mappings[i].first),
                None => (None, 0),
            };
            let binding = match mapping {
                Some(i) => *given.entry((i, v.set, v.binding, v.class)).or_insert_with(|| {
                    let n = bindings.len() as u32;
                    bindings.push(HeapBinding { binding: n, class: v.class, slot_base, mapping: Some(all[i].clone()) });
                    // (An array of the same descriptor in every element, or with an index of its own in each, has no more to find.)
                    let spans = unbounded.iter().find(|u| u.0 == v.set && u.1 == v.binding);
                    if let (Some(u), true) = (spans, all[i].reads_array(v.class)) {
                        open.push(OpenArray { set: v.set, binding: v.binding, plan_binding: n, span: u.2, limit: None });
                    }
                    n
                }),
                None => *unmapped.entry((v.set, v.binding, v.class)).or_insert_with(|| {
                    diag(&format!("heap: set {} binding {} has no mapping", v.set, v.binding));
                    let n = bindings.len() as u32;
                    bindings.push(HeapBinding { binding: n, class: v.class, slot_base: 0, mapping: None });
                    n
                }),
            };
            Some((0, binding))
        });
        match moved {
            Some(w) => Arc::new(w),
            None => words,
        }
    }

    /// The layout of a plan for the stages `infos` (analyses of the retargeted modules), and the plan.
    pub fn finish(mut self, dev: &Device, infos: &[&vk_shader::ShaderInfo]) -> Arc<PipelineLayout> {
        // The images and samplers a module reaches through the heaps by itself (see `vk_shader::NATIVE_RESOURCE_BINDING`) are the
        // descriptors at the offsets their bindings say.
        let native = infos.iter().flat_map(|i| i.resources.iter().map(move |r| (r, i.open_heap.contains(&r.binding))));
        for (r, open) in native.filter(|(r, _)| r.set == 0 && r.binding >= vk_shader::NATIVE_RESOURCE_BINDING) {
            if self.bindings.iter().any(|b| b.binding == r.binding) {
                continue;
            }
            let class = if r.binding >= vk_shader::NATIVE_SAMPLER_BINDING { vk_shader::RESOURCE_SAMPLER } else { vk_shader::RESOURCE_SAMPLED_IMAGE };
            let mapping = Arc::new(Mapping::at_offset(r.binding, class, r.binding & vk_shader::NATIVE_OFFSET_MASK));
            // (An array the module sizes by the heap is as long as the heaps hold descriptors for it, which it ends before the next
            // descriptor at a fixed offset, and the pipeline is made again for: see `array_extents`.)
            if open {
                self.open.push(OpenArray { set: 0, binding: r.binding, plan_binding: r.binding, span: r.count.max(1), limit: None });
            }
            self.mappings.push(mapping.clone());
            self.bindings.push(HeapBinding { binding: r.binding, class, slot_base: 0, mapping: Some(mapping) });
        }
        let mut layout_bindings: Vec<LayoutBinding> = Vec::new();
        for b in &self.bindings {
            let mut kinds = infos.iter().flat_map(|i| i.resources.iter()).filter(|r| r.set == 0 && r.binding == b.binding);
            let Some(first) = kinds.next() else { continue };
            let count = kinds.fold(first.count, |n, r| n.max(r.count)).max(1);
            let push_data = b.mapping.as_ref().is_some_and(|m| m.kind == SourceKind::PushData);
            let (ty, count) = match &first.kind {
                ResourceKind::UniformBuffer { size } if push_data => (VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, (*size).max(4).next_multiple_of(4)),
                other => (descriptor_type(other), count),
            };
            let immutable_samplers = match (ty, b.mapping.as_ref().and_then(|m| m.embedded.clone())) {
                (VK_DESCRIPTOR_TYPE_SAMPLER | VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, Some(s)) => vec![s; count as usize],
                _ => Vec::new(),
            };
            layout_bindings.push(LayoutBinding {
                binding: b.binding,
                ty,
                count,
                stages: VK_SHADER_STAGE_ALL,
                immutable_samplers,
                mutable: Vec::new(),
                flags: 0,
            });
        }
        layout_bindings.sort_by_key(|b| b.binding);
        let set = Arc::new(DescriptorSetLayout { id: dev.next_id(), flags: 0, bindings: layout_bindings });
        for o in &mut self.open {
            let b = self.bindings.iter().find(|b| b.binding == o.plan_binding);
            o.limit = b.and_then(|b| Some(array_limit(b.mapping.as_ref()?, b.slot_base, &self.mappings)));
        }
        let plan = Arc::new(HeapPlan { id: dev.next_id(), bindings: self.bindings, open: self.open });
        Arc::new(PipelineLayout { id: dev.next_id(), sets: vec![set], push_ranges: Vec::new(), heap: Some(plan) })
    }
}

/// The descriptor type a resource of the kind `kind` is bound as.
fn descriptor_type(kind: &ResourceKind) -> VkDescriptorType {
    match kind {
        ResourceKind::UniformBuffer { .. } => VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        ResourceKind::StorageBuffer { .. } => VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        ResourceKind::Tensor { .. } => VK_DESCRIPTOR_TYPE_TENSOR_ARM,
        ResourceKind::SampledImage(_) => VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        ResourceKind::CombinedImageSampler(_) => VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        ResourceKind::Sampler { .. } => VK_DESCRIPTOR_TYPE_SAMPLER,
        ResourceKind::StorageImage(..) | ResourceKind::BufferedStorageImage(_) => VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        ResourceKind::InputAttachment { .. } => VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
        ResourceKind::UniformTexelBuffer(_) => VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
        ResourceKind::StorageTexelBuffer(..) | ResourceKind::BufferedTexelBuffer(_) => VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Reading the descriptors of a plan
// ---------------------------------------------------------------------------------------------------------------

/// What the descriptors of a plan are read from.
pub trait Memory {
    /// `len` bytes of the resource heap from `offset` (zeros past it, or when none is bound).
    fn resource_heap(&mut self, offset: u64, len: u64) -> Vec<u8>;
    /// The same of the sampler heap.
    fn sampler_heap(&mut self, offset: u64, len: u64) -> Vec<u8>;
    /// The device address of byte `offset` of the resource heap and the bytes the heap has from there (`None` without a heap).
    fn resource_heap_at(&self, offset: u64) -> Option<(u64, u64)>;
    /// `len` bytes of the push data of bank `bank` (`VK_NV_push_constant_bank`; 0 without banks) from `offset`.
    fn push(&self, bank: u32, offset: u32, len: u32) -> Vec<u8>;
    /// `len` bytes of the memory at the device address `address`.
    fn device(&mut self, address: u64, len: u64) -> Vec<u8>;
}

fn word(bytes: Vec<u8>) -> u32 {
    bytes.get(..4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
}

fn long(bytes: Vec<u8>) -> u64 {
    bytes.get(..8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()))
}

/// The bytes that one descriptor of a plan is made from.
#[derive(Default, Clone, PartialEq, Eq)]
pub struct Fetched {
    /// The descriptor (zero bytes for none: a null one).
    pub main: Vec<u8>,
    /// The sampler descriptor a combined image sampler is given.
    pub sampler: Vec<u8>,
    /// The contents of a uniform block that the push data is.
    pub inline: Option<Vec<u8>>,
}

/// The fields of the descriptor of a buffer at `address` (the address and the range of a descriptor).
fn buffer_descriptor(class: u32, address: u64) -> Vec<u8> {
    let (ty, range) = match class {
        vk_shader::RESOURCE_UNIFORM_BUFFER => (VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, UNIFORM_RANGE),
        _ => (VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, u64::MAX),
    };
    if address == 0 {
        return vec![0; DESCRIPTOR_SIZE as usize];
    }
    pack((ty as u32 + 1, 0, address, range)).to_vec()
}

/// The elements an array of descriptors that `mapping` gives (from the `slot_base`-th binding of it) has before the descriptor of
/// another of `mappings` at a fixed offset, when its own is at one: the array ends where the next descriptor starts.
fn array_limit(mapping: &Mapping, slot_base: u32, mappings: &[Arc<Mapping>]) -> u32 {
    let stride = u64::from(mapping.array_stride);
    if mapping.kind != SourceKind::ConstantOffset || stride == 0 {
        return ARRAY_CAP;
    }
    let start = u64::from(mapping.heap_offset) + stride * u64::from(slot_base);
    let end = mappings.iter().filter(|o| o.kind == SourceKind::ConstantOffset && u64::from(o.heap_offset) > start).map(|o| u64::from(o.heap_offset)).min();
    end.map_or(ARRAY_CAP, |end| (end - start).div_ceil(stride).min(u64::from(ARRAY_CAP)) as u32)
}

/// The lengths `(set, binding, count)` that the unbounded arrays of a plan have in the heaps as they are: an array is as long as its
/// last descriptor that is not null, up to [`ARRAY_CAP`] and the next mapping. Only the arrays longer than the bindings of their
/// mappings are in it (none: the pipeline has all it needs).
pub fn array_extents(m: &mut dyn Memory, plan: &HeapPlan, set: &DescriptorSetLayout) -> Vec<(u32, u32, u32)> {
    let mut out: Vec<(u32, u32, u32)> = Vec::new();
    for o in &plan.open {
        let (Some(b), Some(lb)) = (plan.binding(o.plan_binding), set.bindings.iter().find(|l| l.binding == o.plan_binding)) else { continue };
        let mut len = o.span;
        for element in o.span..o.limit.unwrap_or(ARRAY_CAP).min(ARRAY_CAP) {
            let f = fetch(m, b, lb, element);
            if f.main.iter().chain(&f.sampler).any(|&x| x != 0) {
                len = element + 1;
            }
        }
        if len == o.span {
            continue;
        }
        match out.iter_mut().find(|e| e.0 == o.set && e.1 == o.binding) {
            Some(e) => e.2 = e.2.max(len),
            None => out.push((o.set, o.binding, len)),
        }
    }
    out.sort_unstable();
    out
}

/// The descriptor of the element `element` of the binding `b` of a plan, whose layout binding is `lb`.
pub fn fetch(m: &mut dyn Memory, b: &HeapBinding, lb: &LayoutBinding, element: u32) -> Fetched {
    let Some(map) = b.mapping.as_ref() else { return Fetched::default() };
    let size = DESCRIPTOR_SIZE;
    let slot = u64::from(b.slot_base + element);
    let is_sampler = b.class == vk_shader::RESOURCE_SAMPLER;
    match map.kind {
        SourceKind::PushData => {
            let n = u32::try_from(lb.count).unwrap_or(0);
            Fetched { inline: Some(m.push(map.push_bank, map.push_offset, n)), ..Fetched::default() }
        }
        SourceKind::PushAddress => Fetched { main: buffer_descriptor(b.class, long(m.push(map.push_bank, map.push_offset, 8))), ..Fetched::default() },
        SourceKind::IndirectAddress => {
            let at = long(m.push(map.push_bank, map.push_offset, 8));
            let address = long(m.device(at.wrapping_add(u64::from(map.address_offset)), 8));
            Fetched { main: buffer_descriptor(b.class, address), ..Fetched::default() }
        }
        SourceKind::HeapData => {
            let offset = u64::from(map.heap_offset) + u64::from(word(m.push(map.push_bank, map.push_offset, 4)));
            let main = match m.resource_heap_at(offset) {
                Some((address, _)) => buffer_descriptor(b.class, address),
                None => Vec::new(),
            };
            Fetched { main, ..Fetched::default() }
        }
        SourceKind::ConstantOffset | SourceKind::PushIndex | SourceKind::IndirectIndex | SourceKind::IndirectIndexArray => {
            // The index of the descriptor in the resource fields of the mapping (`sampler`: the sampler fields) and its byte offset.
            let index = |m: &mut dyn Memory, sampler: bool| -> u64 {
                let (push, address) = if sampler { (map.sampler_push_offset, map.sampler_address_offset) } else { (map.push_offset, map.address_offset) };
                match map.kind {
                    SourceKind::PushIndex => u64::from(word(m.push(map.push_bank, push, 4))),
                    SourceKind::IndirectIndex => {
                        let at = long(m.push(map.push_bank, push, 8));
                        u64::from(word(m.device(at.wrapping_add(u64::from(address)), 4)))
                    }
                    SourceKind::IndirectIndexArray => {
                        let at = long(m.push(map.push_bank, push, 8));
                        u64::from(word(m.device(at.wrapping_add(u64::from(address)).wrapping_add(slot * 4), 4)))
                    }
                    _ => 0,
                }
            };
            let offset_of = |idx: u64, sampler: bool| -> u64 {
                let (base, stride, array) = if sampler { (map.sampler_heap_offset, map.sampler_index_stride, map.sampler_array_stride) } else { (map.heap_offset, map.index_stride, map.array_stride) };
                let array = if map.kind == SourceKind::IndirectIndexArray { 0 } else { u64::from(array) * slot };
                u64::from(base).wrapping_add(idx.wrapping_mul(u64::from(stride))).wrapping_add(array)
            };
            let mut resource_index = index(m, false);
            // A combined image sampler of a mapping that packs both indices in one word: the image's in the low 20 bits, the
            // sampler's in the 12 above.
            let combined = lb.ty == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && map.combined_index;
            let packed_sampler = (resource_index >> 20) & 0xfff;
            if combined {
                resource_index &= 0xf_ffff;
            }
            if is_sampler {
                // (A standalone sampler is in the sampler heap, at the offset the resource fields give.)
                let main = if map.embedded.is_some() { Vec::new() } else { m.sampler_heap(offset_of(resource_index, false), size) };
                return Fetched { main, ..Fetched::default() };
            }
            let mut out = Fetched { main: m.resource_heap(offset_of(resource_index, false), size), ..Fetched::default() };
            if lb.ty == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && map.embedded.is_none() {
                let sampler_index = if combined { packed_sampler } else { index(m, true) };
                out.sampler = m.sampler_heap(offset_of(sampler_index, true), size);
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A heap pair and push data in plain vectors.
    struct Plain {
        resources: Vec<u8>,
        samplers: Vec<u8>,
        push: Vec<u8>,
        memory: Vec<u8>,
    }

    fn slice_of(bytes: &[u8], offset: u64, len: u64) -> Vec<u8> {
        let mut out = vec![0u8; len as usize];
        let from = (offset as usize).min(bytes.len());
        let n = out.len().min(bytes.len() - from);
        out[..n].copy_from_slice(&bytes[from..from + n]);
        out
    }

    impl Memory for Plain {
        fn resource_heap(&mut self, offset: u64, len: u64) -> Vec<u8> {
            slice_of(&self.resources, offset, len)
        }
        fn sampler_heap(&mut self, offset: u64, len: u64) -> Vec<u8> {
            slice_of(&self.samplers, offset, len)
        }
        fn resource_heap_at(&self, offset: u64) -> Option<(u64, u64)> {
            (offset < self.resources.len() as u64).then(|| (0x1000 + offset, self.resources.len() as u64 - offset))
        }
        fn push(&self, bank: u32, offset: u32, len: u32) -> Vec<u8> {
            slice_of(if bank == 0 { &self.push } else { &[] }, u64::from(offset), u64::from(len))
        }
        fn device(&mut self, address: u64, len: u64) -> Vec<u8> {
            slice_of(&self.memory, address, len)
        }
    }

    fn mapping(kind: SourceKind) -> Mapping {
        Mapping {
            set: 0,
            first: 0,
            count: 4,
            mask: vk_shader::RESOURCE_UNIFORM_BUFFER,
            kind,
            heap_offset: 0,
            push_offset: 0,
            push_bank: 0,
            address_offset: 0,
            index_stride: 0,
            array_stride: 0,
            embedded: None,
            embedded_info: None,
            combined_index: false,
            sampler_heap_offset: 0,
            sampler_push_offset: 0,
            sampler_address_offset: 0,
            sampler_index_stride: 0,
            sampler_array_stride: 0,
        }
    }

    fn binding_of(m: Mapping, class: u32, slot_base: u32) -> (HeapBinding, LayoutBinding) {
        let ty = if class == vk_shader::RESOURCE_SAMPLER { VK_DESCRIPTOR_TYPE_SAMPLER } else { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER };
        (
            HeapBinding { binding: 0, class, slot_base, mapping: Some(Arc::new(m)) },
            LayoutBinding { binding: 0, ty, count: 4, stages: VK_SHADER_STAGE_ALL, immutable_samplers: Vec::new(), mutable: Vec::new(), flags: 0 },
        )
    }

    /// A heap whose descriptor `i` is tagged with `i` in its first byte.
    fn numbered(n: usize) -> Vec<u8> {
        let mut heap = vec![0u8; n * 32];
        for i in 0..n {
            heap[i * 32] = i as u8;
        }
        heap
    }

    #[test]
    fn a_constant_offset_reaches_the_descriptor_of_the_slot() {
        let mut m = mapping(SourceKind::ConstantOffset);
        m.heap_offset = 64;
        m.array_stride = 32;
        let (b, lb) = binding_of(m, vk_shader::RESOURCE_UNIFORM_BUFFER, 1);
        let mut mem = Plain { resources: numbered(8), samplers: Vec::new(), push: Vec::new(), memory: Vec::new() };
        // (Slot 1 + element 2 = 3: 64 + 3 * 32 bytes = descriptor 5.)
        assert_eq!(fetch(&mut mem, &b, &lb, 2).main[0], 5);
        assert_eq!(fetch(&mut mem, &b, &lb, 0).main[0], 3);
    }

    #[test]
    fn a_push_index_scales_by_the_index_stride() {
        let mut m = mapping(SourceKind::PushIndex);
        m.push_offset = 4;
        m.index_stride = 64;
        m.array_stride = 32;
        let (b, lb) = binding_of(m, vk_shader::RESOURCE_UNIFORM_BUFFER, 0);
        let mut mem = Plain { resources: numbered(16), samplers: Vec::new(), push: vec![0, 0, 0, 0, 3, 0, 0, 0], memory: Vec::new() };
        // (Index 3 * 64 bytes = descriptor 6, then one array element on.)
        assert_eq!(fetch(&mut mem, &b, &lb, 0).main[0], 6);
        assert_eq!(fetch(&mut mem, &b, &lb, 1).main[0], 7);
    }

    #[test]
    fn an_indirect_index_array_has_an_index_for_each_element() {
        let mut m = mapping(SourceKind::IndirectIndexArray);
        m.push_offset = 0;
        m.address_offset = 8;
        m.index_stride = 32;
        let (b, lb) = binding_of(m, vk_shader::RESOURCE_UNIFORM_BUFFER, 0);
        // The push data holds the address 16; the indices for the elements are the words from 16 + 8.
        let mut memory = vec![0u8; 64];
        for (i, v) in [5u32, 2, 7].iter().enumerate() {
            memory[24 + i * 4..28 + i * 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut mem = Plain { resources: numbered(8), samplers: Vec::new(), push: 16u64.to_le_bytes().to_vec(), memory };
        assert_eq!(fetch(&mut mem, &b, &lb, 0).main[0], 5);
        assert_eq!(fetch(&mut mem, &b, &lb, 1).main[0], 2);
        assert_eq!(fetch(&mut mem, &b, &lb, 2).main[0], 7);
    }

    #[test]
    fn a_zero_stride_is_one_descriptor_for_every_element() {
        let m = mapping(SourceKind::ConstantOffset);
        let (b, lb) = binding_of(m, vk_shader::RESOURCE_UNIFORM_BUFFER, 0);
        let mut mem = Plain { resources: numbered(4), samplers: Vec::new(), push: Vec::new(), memory: Vec::new() };
        assert_eq!(fetch(&mut mem, &b, &lb, 3).main, fetch(&mut mem, &b, &lb, 0).main);
    }

    #[test]
    fn only_a_zero_stride_makes_the_elements_of_an_array_one_descriptor() {
        assert!(mapping(SourceKind::ConstantOffset).repeats(vk_shader::RESOURCE_UNIFORM_BUFFER));
        assert!(mapping(SourceKind::PushIndex).repeats(vk_shader::RESOURCE_SAMPLED_IMAGE));
        // (An array of indices in memory reads one index per element; a stride makes the elements differ.)
        assert!(!mapping(SourceKind::IndirectIndexArray).repeats(vk_shader::RESOURCE_UNIFORM_BUFFER));
        let mut strided = mapping(SourceKind::ConstantOffset);
        strided.array_stride = 32;
        assert!(!strided.repeats(vk_shader::RESOURCE_UNIFORM_BUFFER));
        // A combined image sampler also needs its sampler's stride to be 0, or the sampler to be embedded.
        let mut combined = mapping(SourceKind::ConstantOffset);
        combined.sampler_array_stride = 16;
        assert!(!combined.repeats(vk_shader::RESOURCE_COMBINED_SAMPLED_IMAGE));
        assert!(combined.repeats(vk_shader::RESOURCE_SAMPLED_IMAGE));
    }

    #[test]
    fn push_data_is_the_contents_of_the_block() {
        let mut m = mapping(SourceKind::PushData);
        m.push_offset = 2;
        let (b, mut lb) = binding_of(m, vk_shader::RESOURCE_UNIFORM_BUFFER, 0);
        lb.ty = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
        lb.count = 4;
        let mut mem = Plain { resources: Vec::new(), samplers: Vec::new(), push: vec![9, 9, 1, 2, 3, 4, 9], memory: Vec::new() };
        assert_eq!(fetch(&mut mem, &b, &lb, 0).inline, Some(vec![1, 2, 3, 4]));
    }

    #[test]
    fn a_push_address_makes_a_buffer_descriptor() {
        let mut m = mapping(SourceKind::PushAddress);
        m.push_offset = 0;
        let (b, lb) = binding_of(m, vk_shader::RESOURCE_UNIFORM_BUFFER, 0);
        let mut mem = Plain { resources: Vec::new(), samplers: Vec::new(), push: 0xabc0u64.to_le_bytes().to_vec(), memory: Vec::new() };
        let main = fetch(&mut mem, &b, &lb, 0).main;
        assert_eq!(crate::descbuf::unpack(&main), (VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER as u32 + 1, 0, 0xabc0, UNIFORM_RANGE));
        mem.push = vec![0; 8];
        assert_eq!(fetch(&mut mem, &b, &lb, 0).main, vec![0; 32]);
    }

    #[test]
    fn a_packed_combined_index_has_the_image_in_the_low_bits_and_the_sampler_above() {
        let mut m = mapping(SourceKind::PushIndex);
        m.mask = vk_shader::RESOURCE_SAMPLED_IMAGE;
        m.push_offset = 4;
        m.index_stride = 32;
        m.sampler_index_stride = 32;
        m.combined_index = true;
        let (b, mut lb) = binding_of(m, vk_shader::RESOURCE_SAMPLED_IMAGE, 0);
        lb.ty = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        // (Image 5, sampler 3.)
        let packed = 5u32 | (3 << 20);
        let mut push = vec![0u8; 4];
        push.extend_from_slice(&packed.to_le_bytes());
        let mut mem = Plain { resources: numbered(8), samplers: numbered(4), push, memory: Vec::new() };
        let f = fetch(&mut mem, &b, &lb, 0);
        assert_eq!((f.main[0], f.sampler[0]), (5, 3));
    }

    /// `n` descriptors that are not null.
    fn filled(n: usize) -> Vec<u8> {
        let mut heap = vec![0u8; n * 32];
        for i in 0..n {
            heap[i * 32] = 1;
        }
        heap
    }

    /// The plan of one unbounded array (of a variable at set 0, binding 3) of the mapping `m`, and its layout.
    fn open_plan(m: Mapping, span: u32, limit: Option<u32>) -> (HeapPlan, DescriptorSetLayout) {
        let (b, lb) = binding_of(m, vk_shader::RESOURCE_UNIFORM_BUFFER, 0);
        let open = vec![OpenArray { set: 0, binding: 3, plan_binding: 0, span, limit }];
        (HeapPlan { id: 1, bindings: vec![b], open }, DescriptorSetLayout { id: 2, flags: 0, bindings: vec![lb] })
    }

    fn strided(kind: SourceKind, heap_offset: u32) -> Mapping {
        let mut m = mapping(kind);
        m.heap_offset = heap_offset;
        m.array_stride = 32;
        m
    }

    #[test]
    fn an_unbounded_array_is_as_long_as_the_heap_holds_descriptors() {
        // (The mapping puts the array at descriptor 1: its elements are descriptors 1 to 6, then nothing.)
        let (plan, set) = open_plan(strided(SourceKind::ConstantOffset, 32), 1, None);
        let mut heap = filled(7);
        heap.resize(10 * 32, 0);
        let mut mem = Plain { resources: heap, samplers: Vec::new(), push: Vec::new(), memory: Vec::new() };
        assert_eq!(array_extents(&mut mem, &plan, &set), vec![(0, 3, 6)]);
        // A gap of null descriptors does not end it: the last one that is not null does.
        let mut sparse = vec![0u8; 10 * 32];
        for d in [1usize, 2, 4] {
            sparse[d * 32] = 1;
        }
        mem.resources = sparse;
        assert_eq!(array_extents(&mut mem, &plan, &set), vec![(0, 3, 4)]);
    }

    #[test]
    fn an_unbounded_array_is_not_shorter_than_the_bindings_its_mapping_spans() {
        // (Three bindings, and descriptors for exactly those: nothing to add.)
        let (plan, set) = open_plan(strided(SourceKind::ConstantOffset, 0), 3, None);
        let mut mem = Plain { resources: filled(3), samplers: Vec::new(), push: Vec::new(), memory: Vec::new() };
        assert!(array_extents(&mut mem, &plan, &set).is_empty());
        mem.resources = Vec::new();
        assert!(array_extents(&mut mem, &plan, &set).is_empty());
    }

    #[test]
    fn an_unbounded_array_stops_at_the_limit_the_next_mapping_gives() {
        let (plan, set) = open_plan(strided(SourceKind::ConstantOffset, 0), 1, Some(2));
        let mut mem = Plain { resources: filled(10), samplers: Vec::new(), push: Vec::new(), memory: Vec::new() };
        assert_eq!(array_extents(&mut mem, &plan, &set), vec![(0, 3, 2)]);
        // (And the cap is the most of any.)
        let (plan, set) = open_plan(strided(SourceKind::ConstantOffset, 0), 1, None);
        mem.resources = filled(ARRAY_CAP as usize + 40);
        assert_eq!(array_extents(&mut mem, &plan, &set), vec![(0, 3, ARRAY_CAP)]);
    }

    #[test]
    fn an_unbounded_array_of_a_push_index_starts_at_the_index() {
        let mut m = strided(SourceKind::PushIndex, 0);
        m.index_stride = 64;
        let (plan, set) = open_plan(m, 1, None);
        // (Index 2 is descriptor 4, and the heap holds descriptors up to 8: five elements.)
        let mut mem = Plain { resources: filled(9), samplers: Vec::new(), push: vec![2, 0, 0, 0], memory: Vec::new() };
        assert_eq!(array_extents(&mut mem, &plan, &set), vec![(0, 3, 5)]);
    }

    #[test]
    fn an_array_ends_where_the_next_mapping_at_a_fixed_offset_starts() {
        let a = strided(SourceKind::ConstantOffset, 64);
        let all: Vec<Arc<Mapping>> =
            [strided(SourceKind::ConstantOffset, 64 + 5 * 32), strided(SourceKind::ConstantOffset, 0), strided(SourceKind::PushIndex, 96)].into_iter().map(Arc::new).collect();
        assert_eq!(array_limit(&a, 0, &all), 5);
        // (The second binding of the mapping starts one descriptor on.)
        assert_eq!(array_limit(&a, 1, &all), 4);
        // An end between two descriptors is the end of the one it is in.
        assert_eq!(array_limit(&a, 0, &[Arc::new(strided(SourceKind::ConstantOffset, 64 + 40))]), 2);
        // Nothing after it, or no offset of its own, or no stride: as many as there can be.
        assert_eq!(array_limit(&a, 0, &all[1..]), ARRAY_CAP);
        assert_eq!(array_limit(&strided(SourceKind::PushIndex, 64), 0, &all), ARRAY_CAP);
        assert_eq!(array_limit(&mapping(SourceKind::ConstantOffset), 0, &all), ARRAY_CAP);
    }

    #[test]
    fn the_unbounded_arrays_of_a_stage_are_open_unless_they_are_given_a_length() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../vk-shader/tests/fixtures/runtime_array.frag.spv");
        let bytes = std::fs::read(path).unwrap();
        let words: Arc<Vec<u32>> = Arc::new(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        // Binding 0 is one descriptor, 1 an array of textures and 2 an array of storage blocks (both unbounded): the textures are
        // one after the other from their offset, the blocks all the same descriptor.
        let maps = |first: u32, stride: u32| {
            let mut m = strided(SourceKind::ConstantOffset, first * 32);
            m.first = first;
            m.count = 1;
            m.mask = !0;
            m.array_stride = stride;
            Arc::new(m)
        };
        let mappings = [maps(0, 32), maps(1, 32), maps(2, 0)];
        let mut alloc = Allocation::default();
        let sized = alloc.retarget(words.clone(), &mappings);
        assert_eq!(alloc.open.iter().map(|o| (o.set, o.binding, o.span)).collect::<Vec<_>>(), vec![(0, 1, 1)]);
        let counts = |words: &[u32]| {
            let mut n = vk_shader::analyze(words, "main", vk_shader::Stage::Fragment).unwrap().resources.iter().map(|r| r.count).collect::<Vec<_>>();
            n.sort_unstable();
            n
        };
        assert_eq!(counts(&sized), vec![1, 1, 1]);
        // With a length for it, the array has that many elements and is not open.
        let mut alloc = Allocation::with_extents(&[(0, 1, 4), (0, 7, 9)]);
        let sized = alloc.retarget(words, &mappings);
        assert!(alloc.open.is_empty());
        assert_eq!(counts(&sized), vec![1, 1, 4]);
    }

    #[test]
    fn a_standalone_sampler_is_read_from_the_sampler_heap() {
        let mut m = mapping(SourceKind::ConstantOffset);
        m.mask = vk_shader::RESOURCE_SAMPLER;
        m.heap_offset = 32;
        let (b, lb) = binding_of(m, vk_shader::RESOURCE_SAMPLER, 0);
        let mut mem = Plain { resources: numbered(1), samplers: numbered(4), push: Vec::new(), memory: Vec::new() };
        assert_eq!(fetch(&mut mem, &b, &lb, 0).main[0], 1);
    }

    #[test]
    fn a_mapping_covers_the_variables_of_its_range_and_kinds() {
        let mut m = mapping(SourceKind::ConstantOffset);
        m.first = 2;
        m.count = 2;
        m.mask = vk_shader::RESOURCE_UNIFORM_BUFFER | vk_shader::RESOURCE_READ_ONLY_STORAGE_BUFFER;
        let var = |set, binding, class| HeapVariable { id: 1, set, binding, class, count: 1 };
        assert!(m.covers(&var(0, 2, vk_shader::RESOURCE_UNIFORM_BUFFER)));
        assert!(m.covers(&var(0, 3, vk_shader::RESOURCE_READ_ONLY_STORAGE_BUFFER)));
        assert!(!m.covers(&var(0, 4, vk_shader::RESOURCE_UNIFORM_BUFFER)));
        assert!(!m.covers(&var(0, 1, vk_shader::RESOURCE_UNIFORM_BUFFER)));
        assert!(!m.covers(&var(1, 2, vk_shader::RESOURCE_UNIFORM_BUFFER)));
        assert!(!m.covers(&var(0, 2, vk_shader::RESOURCE_SAMPLER)));
    }
}
