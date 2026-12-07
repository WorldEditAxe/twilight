//! `VK_EXT_descriptor_buffer`: descriptors that live in the application's buffers.
//!
//! A descriptor is 32 bytes whatever its type (`DESCRIPTOR_SIZE`): a tag (the descriptor type plus one; zero for a null
//! descriptor), a format (texel buffers) and two numbers. A buffer is named by its device address and range, an image view
//! and a sampler by the number the object was given (`ImageView::desc_id`, `Sampler::desc_id`; the device remembers the
//! objects of the numbers it handed out, weakly, so a descriptor of an object that is gone is a null one). The numbers are what
//! the opaque capture data of the objects holds, so an object created again from it gets the same descriptor.
//!
//! The descriptors of a set sit at the offsets [`buffer_layout`] gives, in binding order, each array element one descriptor
//! (an inline uniform block holds its bytes). Nothing reads them until a draw or a dispatch: the sets the application bound
//! with offsets into its descriptor buffers are then read, decoded into a [`DescriptorSet`] (cached by the buffer and the
//! offset, changed in place when the bytes changed) and used like any bound set.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use vk_types::*;

use crate::bufview::BufferView;
use crate::descriptor::{image_descriptor, Descriptor, DescriptorSet, DescriptorSetLayout, LayoutBinding};
use crate::device::Device;
use crate::resource::{Buffer, ImageView, Sampler};
use crate::tensor::TensorView;
use crate::util::{align_up, find, lock};

/// The bytes of a descriptor of any type.
pub const DESCRIPTOR_SIZE: u64 = 32;
/// `descriptorBufferOffsetAlignment`: the alignment of the offset of a set in a buffer, and of the size of a set.
pub const OFFSET_ALIGNMENT: u64 = 64;
/// The bytes of a tensor descriptor (`VkPhysicalDeviceDescriptorBufferTensorPropertiesARM::tensorDescriptorSize`): the 32 of the others
/// and 32 more, zero.
pub const TENSOR_DESCRIPTOR_SIZE: u64 = 64;
/// The bytes of the opaque capture data of every kind of object.
pub const CAPTURE_SIZE: usize = 8;
/// The most descriptor buffers bound at a time, and of each of the two kinds.
pub const MAX_BINDINGS: u32 = 32;

/// The objects descriptors name by number (see the module description).
#[derive(Default)]
pub struct Objects {
    views: Mutex<HashMap<u64, Weak<ImageView>>>,
    samplers: Mutex<HashMap<u64, Weak<Sampler>>>,
    tensors: Mutex<HashMap<u64, Weak<TensorView>>>,
}

/// The number of an object, given when first asked for.
fn number(dev: &Device, slot: &AtomicU64) -> u64 {
    let id = slot.load(Ordering::SeqCst);
    if id != 0 {
        return id;
    }
    // (Zero is the number of none.)
    let new = dev.next_id() + 1;
    match slot.compare_exchange(0, new, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => new,
        Err(taken) => taken,
    }
}

fn remember<T>(map: &Mutex<HashMap<u64, Weak<T>>>, id: u64, object: &Arc<T>) {
    let mut m = lock(map);
    if m.len() >= 4096 {
        m.retain(|_, w| w.strong_count() > 0);
    }
    m.insert(id, Arc::downgrade(object));
}

impl Objects {
    pub fn view_number(&self, dev: &Device, view: &Arc<ImageView>) -> u64 {
        let id = number(dev, &view.desc_id);
        remember(&self.views, id, view);
        id
    }

    /// The number of `view` when it has none yet is `wanted` (descriptors written to a heap name views by numbers that depend on the view alone).
    pub fn view_number_as(&self, view: &Arc<ImageView>, wanted: u64) -> u64 {
        let id = match view.desc_id.compare_exchange(0, wanted, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => wanted,
            Err(taken) => taken,
        };
        remember(&self.views, id, view);
        id
    }

    pub fn sampler_number_as(&self, sampler: &Arc<Sampler>, wanted: u64) -> u64 {
        let id = match sampler.desc_id.compare_exchange(0, wanted, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => wanted,
            Err(taken) => taken,
        };
        remember(&self.samplers, id, sampler);
        id
    }

    pub fn sampler_number(&self, dev: &Device, sampler: &Arc<Sampler>) -> u64 {
        let id = number(dev, &sampler.desc_id);
        remember(&self.samplers, id, sampler);
        id
    }

    /// Makes a view created from opaque capture data known by the number the data holds: the descriptors written before the captured
    /// view was destroyed name it by that number, and nothing asks the new view for its number again (see [`captured_id`]).
    pub fn view_replayed(&self, view: &Arc<ImageView>) {
        let id = view.desc_id.load(Ordering::SeqCst);
        if id != 0 {
            remember(&self.views, id, view);
        }
    }

    /// The same for a sampler.
    pub fn sampler_replayed(&self, sampler: &Arc<Sampler>) {
        let id = sampler.desc_id.load(Ordering::SeqCst);
        if id != 0 {
            remember(&self.samplers, id, sampler);
        }
    }

    /// The number of a tensor view: where it lives (the map holds it weakly, so no other view takes the place while it is known).
    pub fn tensor_number(&self, view: &Arc<TensorView>) -> u64 {
        let id = Arc::as_ptr(view) as usize as u64;
        remember(&self.tensors, id, view);
        id
    }

    fn tensor(&self, id: u64) -> Option<Arc<TensorView>> {
        lock(&self.tensors).get(&id)?.upgrade()
    }

    fn view(&self, id: u64) -> Option<Arc<ImageView>> {
        lock(&self.views).get(&id)?.upgrade()
    }

    fn sampler(&self, id: u64) -> Option<Arc<Sampler>> {
        lock(&self.samplers).get(&id)?.upgrade()
    }
}

/// The number the opaque capture data chained to the `pNext` chain `chain` of a valid create info holds (0 without any).
pub fn captured_id(chain: *const c_void) -> u64 {
    // SAFETY: the chain of a valid create info; the data is `CAPTURE_SIZE` bytes of what a capture call wrote.
    match unsafe { find::<VkOpaqueCaptureDescriptorDataCreateInfoEXT>(chain) } {
        Some(c) if !c.opaqueCaptureDescriptorData.is_null() => unsafe { (c.opaqueCaptureDescriptorData as *const u64).read_unaligned() },
        _ => 0,
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Layouts
// ---------------------------------------------------------------------------------------------------------------

/// Where the bindings of a layout are in a descriptor buffer.
pub struct BufferLayout {
    /// The byte offset of each binding (same order as `DescriptorSetLayout::bindings`).
    pub offsets: Vec<u64>,
    /// The bytes the set takes (a multiple of the offset alignment); zero for the layout of embedded immutable samplers.
    pub size: u64,
}

/// The bytes an element of the binding `b` takes: a descriptor, and one more for each plane of a combined image sampler whose
/// immutable sampler converts a multi-planar format (the `combinedImageSamplerDescriptorCount` of the format).
pub fn element_size(b: &LayoutBinding) -> u64 {
    if b.ty == VK_DESCRIPTOR_TYPE_TENSOR_ARM {
        return TENSOR_DESCRIPTOR_SIZE;
    }
    let planes = match b.ty {
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER => b.immutable_samplers.iter().filter_map(|s| s.ycbcr.as_ref()).map(|c| c.planes.extra() as u64 + 1).max().unwrap_or(1),
        _ => 1,
    };
    planes * DESCRIPTOR_SIZE
}

pub fn buffer_layout(layout: &DescriptorSetLayout) -> BufferLayout {
    if layout.flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT != 0 {
        return BufferLayout { offsets: vec![0; layout.bindings.len()], size: 0 };
    }
    let mut at = 0;
    let mut offsets = Vec::with_capacity(layout.bindings.len());
    for b in &layout.bindings {
        at = align_up(at, DESCRIPTOR_SIZE);
        offsets.push(at);
        at += match b.ty {
            VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => b.count as u64,
            _ => b.count as u64 * element_size(b),
        };
    }
    BufferLayout { offsets, size: align_up(at, OFFSET_ALIGNMENT) }
}

// ---------------------------------------------------------------------------------------------------------------
// Making descriptors (vkGetDescriptorEXT)
// ---------------------------------------------------------------------------------------------------------------

/// The fields of a descriptor: tag, format, and the two numbers.
pub(crate) type Fields = (u32, u32, u64, u64);

pub(crate) fn pack((tag, format, a, b): Fields) -> [u8; DESCRIPTOR_SIZE as usize] {
    let mut out = [0u8; DESCRIPTOR_SIZE as usize];
    out[0..4].copy_from_slice(&tag.to_le_bytes());
    out[4..8].copy_from_slice(&format.to_le_bytes());
    out[8..16].copy_from_slice(&a.to_le_bytes());
    out[16..24].copy_from_slice(&b.to_le_bytes());
    out
}

pub(crate) fn unpack(bytes: &[u8]) -> Fields {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let long = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
    (word(0), word(4), long(8), long(16))
}

/// The descriptor `info` asks for, written to `out` (`out.len()` bytes; the rest of the 32 stay zero).
///
/// # Safety
/// `info` must be a valid `VkDescriptorGetInfoEXT` whose data names live objects.
pub unsafe fn write_descriptor(dev: &Device, info: &VkDescriptorGetInfoEXT, out: &mut [u8]) {
    let ty = info.r#type;
    let tag = ty as u32 + 1;
    // SAFETY: the union member the type selects is the valid one; the objects are live.
    let fields: Fields = unsafe {
        match ty {
            VK_DESCRIPTOR_TYPE_SAMPLER => match info.data.pSampler.as_ref().filter(|s| !s.is_null()) {
                Some(&s) => (tag, 0, 0, dev.desc_objects.sampler_number(dev, &Sampler::arc_from_vk(s))),
                None => (0, 0, 0, 0),
            },
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
            | VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
            | VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
            | VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT => match info.data.pCombinedImageSampler.as_ref() {
                Some(i) => {
                    let view = if i.imageView.is_null() { 0 } else { dev.desc_objects.view_number(dev, &ImageView::arc_from_vk(i.imageView)) };
                    let sampler = if ty == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && !i.sampler.is_null() {
                        dev.desc_objects.sampler_number(dev, &Sampler::arc_from_vk(i.sampler))
                    } else {
                        0
                    };
                    if view == 0 && sampler == 0 {
                        (0, 0, 0, 0)
                    } else {
                        (tag, 0, view, sampler)
                    }
                }
                None => (0, 0, 0, 0),
            },
            // (The tensor view is chained to the info.)
            VK_DESCRIPTOR_TYPE_TENSOR_ARM => match find::<VkDescriptorGetTensorInfoARM>(info.pNext) {
                Some(t) if !t.tensorView.is_null() => (tag, 0, dev.desc_objects.tensor_number(&TensorView::arc_from_vk(t.tensorView)), 0),
                _ => (0, 0, 0, 0),
            },
            VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
            | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER
            | VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
            | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER => match info.data.pUniformBuffer.as_ref() {
                Some(a) if a.address != 0 => (tag, a.format as u32, a.address, a.range),
                _ => (0, 0, 0, 0),
            },
            _ => (0, 0, 0, 0),
        }
    };
    let bytes = pack(fields);
    let n = out.len().min(bytes.len());
    out.fill(0);
    out[..n].copy_from_slice(&bytes[..n]);
}

/// The opaque capture data of the view `view`.
///
/// # Safety
/// `view` must be a live handle and `out` valid for `CAPTURE_SIZE` bytes.
pub unsafe fn capture_view(dev: &Device, view: VkImageView, out: *mut c_void) {
    // SAFETY: per the contract above.
    unsafe { (out as *mut u64).write_unaligned(dev.desc_objects.view_number(dev, &ImageView::arc_from_vk(view))) }
}

/// The opaque capture data of the sampler `sampler`.
///
/// # Safety
/// `sampler` must be a live handle and `out` valid for `CAPTURE_SIZE` bytes.
pub unsafe fn capture_sampler(dev: &Device, sampler: VkSampler, out: *mut c_void) {
    // SAFETY: per the contract above.
    unsafe { (out as *mut u64).write_unaligned(dev.desc_objects.sampler_number(dev, &Sampler::arc_from_vk(sampler))) }
}

// ---------------------------------------------------------------------------------------------------------------
// Reading descriptors (at a draw or a dispatch)
// ---------------------------------------------------------------------------------------------------------------

/// A set decoded from a descriptor buffer, and the bytes it was decoded from.
pub struct Decoded {
    pub set: Arc<DescriptorSet>,
    raw: Vec<u8>,
}

/// The sets decoded so far, by (layout, descriptor buffer, offset).
pub type Cache = HashMap<(u64, u64, u64), Decoded>;

/// The buffer `[address, address + range)` lies in, the offset in it and the range the buffer holds of it.
fn buffer_at(dev: &Device, address: u64, range: u64) -> Option<(Arc<Buffer>, u64, u64)> {
    if address == 0 {
        return None;
    }
    let (buffer, offset) = dev.resolve_address(address, range.max(1)).or_else(|| dev.resolve_address(address, 1))?;
    let range = range.min(buffer.size.saturating_sub(offset));
    Some((buffer, offset, range))
}

/// The descriptor of type `ty` that the fields of a descriptor name (`x` and `y` are its two numbers; a combined image sampler takes
/// its sampler from the number `sampler`, a layout's immutable sampler first).
fn describe(dev: &Arc<Device>, ty: VkDescriptorType, format: u32, x: u64, y: u64, sampler: u64, immutable: Option<Arc<Sampler>>) -> Descriptor {
    let objects = &dev.desc_objects;
    match ty {
        VK_DESCRIPTOR_TYPE_SAMPLER => match immutable.or_else(|| objects.sampler(y)) {
            Some(s) => image_descriptor(ty, None, Some(s)),
            None => Descriptor::None,
        },
        VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER => {
            let sampler = immutable.or_else(|| objects.sampler(sampler));
            image_descriptor(ty, objects.view(x), sampler)
        }
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE | VK_DESCRIPTOR_TYPE_STORAGE_IMAGE | VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT => match objects.view(x) {
            Some(v) => image_descriptor(ty, Some(v), None),
            None => Descriptor::None,
        },
        VK_DESCRIPTOR_TYPE_TENSOR_ARM => match objects.tensor(x) {
            Some(v) => Descriptor::Tensor(v),
            None => Descriptor::None,
        },
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER => match buffer_at(dev, x, y) {
            Some((buffer, offset, range)) => Descriptor::Buffer { buffer, offset, range },
            None => Descriptor::None,
        },
        VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => match buffer_at(dev, x, y) {
            Some((buffer, offset, range)) => match BufferView::create(dev, buffer, format as VkFormat, offset, range) {
                Ok(v) => Descriptor::TexelBuffer(v),
                Err(_) => Descriptor::None,
            },
            None => Descriptor::None,
        },
        _ => Descriptor::None,
    }
}

/// The descriptor of the element `element` of a binding of the layout of a heap pipeline (`b.ty` is what the shader declares): `chunk`
/// is the 32 bytes of the resource heap that describe it (the sampler heap's, for a sampler), `sampler` those of the sampler heap that
/// a combined image sampler is given. A descriptor whose type is not the binding's is read as the binding's (the heap holds a sampled
/// image where a combined image sampler is declared).
pub fn decode_heap_element(dev: &Arc<Device>, b: &LayoutBinding, element: usize, chunk: Option<&[u8]>, sampler: Option<&[u8]>) -> Descriptor {
    let immutable = b.immutable_samplers.get(element).cloned();
    let (tag, format, x, y) = chunk.map(unpack).unwrap_or((0, 0, 0, 0));
    let sampler_number = sampler.map(unpack).filter(|f| f.0 != 0).map_or(0, |f| f.3);
    if tag == 0 {
        // (A sampler fixed by the mapping needs no descriptor.)
        return match (b.ty, immutable) {
            (VK_DESCRIPTOR_TYPE_SAMPLER | VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, Some(s)) => image_descriptor(b.ty, None, Some(s)),
            _ => Descriptor::None,
        };
    }
    let d = describe(dev, b.ty, format, x, y, sampler_number, immutable);
    if matches!(d, Descriptor::None) {
        crate::util::diag(&format!("descbuf: the heap descriptor of type {} at binding {} element {element} names no live object (x {x:#x}, y {y:#x})", tag.wrapping_sub(1), b.binding));
    }
    d
}

/// The descriptor of the element `element` of the binding `b` that the 32 bytes `chunk` hold (`None`: there are no bytes), and
/// the type it is of (0 for a null one).
fn decode_element(dev: &Arc<Device>, b: &LayoutBinding, element: usize, chunk: Option<&[u8]>) -> (Descriptor, VkDescriptorType) {
    let immutable = b.immutable_samplers.get(element).cloned();
    let (tag, format, x, y) = chunk.map(unpack).unwrap_or((0, 0, 0, 0));
    let ty = tag.wrapping_sub(1) as VkDescriptorType;
    let wanted = match b.ty {
        VK_DESCRIPTOR_TYPE_MUTABLE_EXT => b.mutable.is_empty() || b.mutable.contains(&ty),
        own => own == ty,
    };
    if tag == 0 || !wanted {
        // (A sampler fixed by the layout needs no descriptor.)
        let d = match (b.ty, immutable) {
            (VK_DESCRIPTOR_TYPE_SAMPLER | VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, Some(s)) => image_descriptor(b.ty, None, Some(s)),
            _ => Descriptor::None,
        };
        return (d, 0);
    }
    let d = describe(dev, ty, format, x, y, y, immutable);
    if matches!(d, Descriptor::None) {
        crate::util::diag(&format!("descbuf: the descriptor of type {ty} at binding {} element {element} names no live object (x {x:#x}, y {y:#x})", b.binding));
    }
    (d, ty)
}

/// The set of `layout` whose descriptors are the `bytes` of a descriptor buffer (laid out as `lay` says). The set cached under
/// `key` is brought up to date (only the descriptors whose bytes changed are made again) when there is one.
pub fn decode(dev: &Arc<Device>, cache: &mut Cache, key: (u64, u64, u64), layout: &Arc<DescriptorSetLayout>, lay: &BufferLayout, bytes: &[u8]) -> Arc<DescriptorSet> {
    let entry = cache.entry(key).or_insert_with(|| Decoded { set: DescriptorSet::new(dev, layout), raw: Vec::new() });
    if entry.raw == bytes {
        return entry.set.clone();
    }
    let fresh = entry.raw.len() != bytes.len();
    let mut changed = fresh;
    {
        let mut data = lock(&entry.set.data);
        for (bi, b) in layout.bindings.iter().enumerate() {
            let base = lay.offsets[bi] as usize;
            if b.ty == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK {
                let mut block = vec![0u8; b.count as usize];
                if let Some(src) = bytes.get(base..) {
                    let n = src.len().min(block.len());
                    block[..n].copy_from_slice(&src[..n]);
                }
                if let Some(slot) = data.slots[bi].get_mut(0) {
                    if !matches!(slot, Descriptor::Inline(old) if *old == block) {
                        *slot = Descriptor::Inline(block);
                        changed = true;
                    }
                }
                continue;
            }
            for element in 0..data.slots[bi].len() {
                let at = base + element * element_size(b) as usize;
                let chunk = bytes.get(at..at + DESCRIPTOR_SIZE as usize);
                if !fresh && chunk == entry.raw.get(at..at + DESCRIPTOR_SIZE as usize) {
                    continue;
                }
                let (d, ty) = decode_element(dev, b, element, chunk);
                data.slots[bi][element] = d;
                if let Some(t) = data.types[bi].get_mut(element) {
                    *t = ty;
                }
                changed = true;
            }
        }
        if changed {
            data.version += 1;
        }
    }
    entry.raw = bytes.to_vec();
    entry.set.clone()
}

/// The set of the immutable samplers of an embedded-sampler layout (one per layout).
pub fn embedded(dev: &Arc<Device>, cache: &mut Cache, layout: &Arc<DescriptorSetLayout>) -> Arc<DescriptorSet> {
    cache.entry((layout.id, u64::MAX, 0)).or_insert_with(|| Decoded { set: DescriptorSet::new(dev, layout), raw: Vec::new() }).set.clone()
}

// ---------------------------------------------------------------------------------------------------------------
// Properties
// ---------------------------------------------------------------------------------------------------------------

/// `VkPhysicalDeviceDescriptorBufferPropertiesEXT`.
pub fn properties(v: &mut VkPhysicalDeviceDescriptorBufferPropertiesEXT) {
    let size = DESCRIPTOR_SIZE as usize;
    // An image view and a sampler of a combined descriptor are one descriptor of both.
    v.combinedImageSamplerDescriptorSingleArray = VK_TRUE;
    // (A descriptor buffer is read when a draw or a dispatch runs, so the buffer for push descriptors is only asked for.)
    v.bufferlessPushDescriptors = VK_FALSE;
    // Nothing is made when a command buffer is submitted.
    v.allowSamplerImageViewPostSubmitCreation = VK_TRUE;
    v.descriptorBufferOffsetAlignment = OFFSET_ALIGNMENT;
    v.maxDescriptorBufferBindings = MAX_BINDINGS;
    v.maxResourceDescriptorBufferBindings = MAX_BINDINGS;
    v.maxSamplerDescriptorBufferBindings = MAX_BINDINGS;
    v.maxEmbeddedImmutableSamplerBindings = MAX_BINDINGS;
    v.maxEmbeddedImmutableSamplers = 4000;
    v.bufferCaptureReplayDescriptorDataSize = CAPTURE_SIZE;
    v.imageCaptureReplayDescriptorDataSize = CAPTURE_SIZE;
    v.imageViewCaptureReplayDescriptorDataSize = CAPTURE_SIZE;
    v.samplerCaptureReplayDescriptorDataSize = CAPTURE_SIZE;
    v.accelerationStructureCaptureReplayDescriptorDataSize = 0;
    v.samplerDescriptorSize = size;
    v.combinedImageSamplerDescriptorSize = size;
    v.sampledImageDescriptorSize = size;
    v.storageImageDescriptorSize = size;
    v.uniformTexelBufferDescriptorSize = size;
    v.robustUniformTexelBufferDescriptorSize = size;
    v.storageTexelBufferDescriptorSize = size;
    v.robustStorageTexelBufferDescriptorSize = size;
    v.uniformBufferDescriptorSize = size;
    v.robustUniformBufferDescriptorSize = size;
    v.storageBufferDescriptorSize = size;
    v.robustStorageBufferDescriptorSize = size;
    v.inputAttachmentDescriptorSize = size;
    v.accelerationStructureDescriptorSize = 0;
    v.maxSamplerDescriptorBufferRange = 1 << 30;
    v.maxResourceDescriptorBufferRange = 1 << 30;
    v.samplerDescriptorBufferAddressSpaceSize = 1 << 32;
    v.resourceDescriptorBufferAddressSpaceSize = 1 << 32;
    v.descriptorBufferAddressSpaceSize = 1 << 32;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_survive_packing() {
        let f = (VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER as u32 + 1, 37, 0x1234_5678_9abc, 4096);
        assert_eq!(unpack(&pack(f)), f);
        assert_eq!(pack((0, 0, 0, 0)), [0u8; 32]);
    }

    #[test]
    fn a_tag_is_the_type_plus_one() {
        // (Zero is the null descriptor, and the 0xcc fill a test leaves in a fresh buffer is no type.)
        assert_eq!(pack((VK_DESCRIPTOR_TYPE_SAMPLER as u32 + 1, 0, 0, 0))[0], 1);
        assert!(unpack(&[0xcc; 32]).0 > VK_DESCRIPTOR_TYPE_MUTABLE_EXT as u32 + 1);
    }

    fn layout(dev: &Arc<Device>, flags: VkDescriptorSetLayoutCreateFlags, bindings: &[(u32, VkDescriptorType, u32)]) -> Arc<DescriptorSetLayout> {
        let b: Vec<VkDescriptorSetLayoutBinding> = bindings
            .iter()
            .map(|&(binding, ty, count)| VkDescriptorSetLayoutBinding {
                binding,
                descriptorType: ty,
                descriptorCount: count,
                stageFlags: VK_SHADER_STAGE_ALL,
                pImmutableSamplers: std::ptr::null(),
            })
            .collect();
        let mut ci: VkDescriptorSetLayoutCreateInfo = unsafe { std::mem::zeroed() };
        ci.flags = flags;
        ci.bindingCount = b.len() as u32;
        ci.pBindings = b.as_ptr();
        // SAFETY: `b` outlives the call.
        unsafe { DescriptorSetLayout::from_create_info(dev, &ci).unwrap() }
    }

    #[test]
    fn the_bindings_follow_each_other_and_the_set_is_aligned() {
        let dev = crate::testutil::test_device();
        let l = layout(
            &dev,
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
            &[(5, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 20), (0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1), (2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 3)],
        );
        let lay = buffer_layout(&l);
        // (Binding order: 0, 2, 5.)
        assert_eq!(lay.offsets, vec![0, 32, 128]);
        assert_eq!(lay.size, 192);
        let embedded = layout(&dev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT, &[(0, VK_DESCRIPTOR_TYPE_SAMPLER, 2)]);
        assert_eq!(buffer_layout(&embedded).size, 0);
    }

    fn sampler_info(dev: &Arc<Device>) -> Arc<Sampler> {
        let mut ci: VkSamplerCreateInfo = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        Sampler::new(dev, &ci)
    }

    fn sampler_bytes(dev: &Arc<Device>, sampler: &Arc<Sampler>) -> Vec<u8> {
        let handle = sampler.clone().into_vk();
        let mut info: VkDescriptorGetInfoEXT = unsafe { std::mem::zeroed() };
        info.r#type = VK_DESCRIPTOR_TYPE_SAMPLER;
        info.data.pSampler = &handle;
        let mut out = vec![0xcc; DESCRIPTOR_SIZE as usize];
        // SAFETY: the handle is live until it is destroyed below.
        unsafe {
            write_descriptor(dev, &info, &mut out);
            Sampler::destroy_vk(handle);
        }
        out
    }

    #[test]
    fn a_set_holds_what_the_bytes_name_and_changes_only_when_they_do() {
        let dev = crate::testutil::test_device();
        let l = layout(&dev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, &[(0, VK_DESCRIPTOR_TYPE_SAMPLER, 2), (1, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 8)]);
        let lay = buffer_layout(&l);
        let sampler = sampler_info(&dev);
        let mut bytes = vec![0xcc; lay.size as usize];
        bytes[..32].copy_from_slice(&sampler_bytes(&dev, &sampler));
        bytes[lay.offsets[1] as usize..][..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let mut cache = Cache::new();
        let key = (l.id, 7, 0);
        let set = decode(&dev, &mut cache, key, &l, &lay, &bytes);
        {
            let data = lock(&set.data);
            // (The second sampler was never written: 0xcc is no type.)
            assert!(matches!(&data.slots[0][0], Descriptor::Image { sampler: Some(s), .. } if Arc::ptr_eq(s, &sampler)));
            assert!(matches!(&data.slots[0][1], Descriptor::None));
            assert!(matches!(&data.slots[1][0], Descriptor::Inline(b) if b[..] == [1, 2, 3, 4, 5, 6, 7, 8]));
        }
        let version = lock(&set.data).version;
        // The same bytes are the same set, untouched.
        let again = decode(&dev, &mut cache, key, &l, &lay, &bytes);
        assert!(Arc::ptr_eq(&set, &again) && lock(&again.data).version == version);
        // A descriptor that is written again changes the set in place.
        let other = sampler_info(&dev);
        bytes[32..64].copy_from_slice(&sampler_bytes(&dev, &other));
        let third = decode(&dev, &mut cache, key, &l, &lay, &bytes);
        assert!(Arc::ptr_eq(&set, &third));
        let data = lock(&third.data);
        assert!(data.version > version);
        assert!(matches!(&data.slots[0][1], Descriptor::Image { sampler: Some(s), .. } if Arc::ptr_eq(s, &other)));
    }

    #[test]
    fn the_descriptor_of_a_destroyed_object_is_null() {
        let dev = crate::testutil::test_device();
        let l = layout(&dev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, &[(0, VK_DESCRIPTOR_TYPE_SAMPLER, 1)]);
        let lay = buffer_layout(&l);
        let sampler = sampler_info(&dev);
        let bytes = sampler_bytes(&dev, &sampler);
        drop(sampler);
        let set = decode(&dev, &mut Cache::new(), (l.id, 1, 0), &l, &lay, &bytes);
        assert!(matches!(&lock(&set.data).slots[0][0], Descriptor::None));
    }

    #[test]
    fn capture_data_gives_a_new_object_the_number_of_the_old_one() {
        let dev = crate::testutil::test_device();
        let old = sampler_info(&dev);
        let number = dev.desc_objects.sampler_number(&dev, &old);
        assert_ne!(number, 0);
        assert_eq!(dev.desc_objects.sampler_number(&dev, &old), number);
        drop(old);
        let mut chained: VkOpaqueCaptureDescriptorDataCreateInfoEXT = unsafe { std::mem::zeroed() };
        chained.sType = VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT;
        chained.opaqueCaptureDescriptorData = &number as *const u64 as *const c_void;
        let mut ci: VkSamplerCreateInfo = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        ci.pNext = &chained as *const _ as *const c_void;
        let new = Sampler::new(&dev, &ci);
        assert_eq!(dev.desc_objects.sampler_number(&dev, &new), number);
        assert!(Arc::ptr_eq(&dev.desc_objects.sampler(number).unwrap(), &new));
    }

    #[test]
    fn a_sampler_created_from_capture_data_is_named_by_the_descriptor_written_before_it_was_destroyed() {
        let dev = crate::testutil::test_device();
        let l = layout(&dev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, &[(0, VK_DESCRIPTOR_TYPE_SAMPLER, 1)]);
        let lay = buffer_layout(&l);
        let old = sampler_info(&dev);
        let bytes = sampler_bytes(&dev, &old);
        let number = dev.desc_objects.sampler_number(&dev, &old);
        drop(old);
        let mut chained: VkOpaqueCaptureDescriptorDataCreateInfoEXT = unsafe { std::mem::zeroed() };
        chained.sType = VK_STRUCTURE_TYPE_OPAQUE_CAPTURE_DESCRIPTOR_DATA_CREATE_INFO_EXT;
        chained.opaqueCaptureDescriptorData = &number as *const u64 as *const c_void;
        let mut ci: VkSamplerCreateInfo = unsafe { std::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        ci.pNext = &chained as *const _ as *const c_void;
        let new = Sampler::new(&dev, &ci);
        // (Nothing asks the new sampler for its number: the descriptor in the buffer is the one written for the old one.)
        dev.desc_objects.sampler_replayed(&new);
        let set = decode(&dev, &mut Cache::new(), (l.id, 1, 0), &l, &lay, &bytes);
        assert!(matches!(&lock(&set.data).slots[0][0], Descriptor::Image { sampler: Some(s), .. } if Arc::ptr_eq(s, &new)));
    }

    #[test]
    fn the_properties_are_within_the_limits_of_the_extension() {
        let mut p: VkPhysicalDeviceDescriptorBufferPropertiesEXT = unsafe { std::mem::zeroed() };
        properties(&mut p);
        assert!(p.descriptorBufferOffsetAlignment <= 256 && p.descriptorBufferOffsetAlignment.is_power_of_two());
        assert!(p.maxDescriptorBufferBindings >= 3);
        assert!(p.maxEmbeddedImmutableSamplers >= 2032);
        assert!(p.maxResourceDescriptorBufferRange >= ((1 << 20) - (1 << 15)) * DESCRIPTOR_SIZE);
        assert!(p.samplerDescriptorBufferAddressSpaceSize >= 1 << 27);
        assert!(p.robustUniformBufferDescriptorSize <= 256 && p.combinedImageSamplerDescriptorSize <= 256);
    }
}
