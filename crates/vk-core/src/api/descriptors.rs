//! Descriptor set layouts, pools, sets, updates and update templates.

use std::ffi::c_void;
use std::sync::Arc;

use vk_types::*;

use super::{device_of, put, tri};
use crate::descriptor::{update_sets, DescriptorPool, DescriptorSetLayout};
use crate::handle::np_handle;
use crate::util::{find, find_mut, slice};

pub unsafe extern "system" fn vkCreateDescriptorSetLayout(
    device: VkDevice,
    pCreateInfo: *const VkDescriptorSetLayoutCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pSetLayout: *mut VkDescriptorSetLayout,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let layout = tri!(DescriptorSetLayout::from_create_info(device_of(device), &*pCreateInfo));
        put(pSetLayout, layout.into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyDescriptorSetLayout(
    device: VkDevice,
    descriptorSetLayout: VkDescriptorSetLayout,
    pAllocator: *const VkAllocationCallbacks,
) {
    // SAFETY: a handle made by vkCreateDescriptorSetLayout.
    unsafe { DescriptorSetLayout::destroy_vk(descriptorSetLayout) }
}

pub unsafe extern "system" fn vkGetDescriptorSetLayoutSupport(
    device: VkDevice,
    pCreateInfo: *const VkDescriptorSetLayoutCreateInfo,
    pSupport: *mut VkDescriptorSetLayoutSupport,
) {
    // SAFETY: valid handles and output.
    unsafe {
        let layout = DescriptorSetLayout::from_create_info(device_of(device), &*pCreateInfo);
        (*pSupport).supported = layout.is_ok() as VkBool32;
        // The variable-count binding can hold as many descriptors as the layout says.
        if let Some(v) = find_mut::<VkDescriptorSetVariableDescriptorCountLayoutSupport>((*pSupport).pNext) {
            // (What the device has of its type less what the other bindings of the layout take: whatever count the layout was asked with.)
            v.maxVariableDescriptorCount = layout
                .ok()
                .and_then(|l| {
                    let b = l.bindings.iter().find(|b| b.flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT != 0)?;
                    let limits = &device_of(device).physical.limits;
                    let cap = match b.ty {
                        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER => limits.maxDescriptorSetUniformBuffers,
                        VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT => limits.maxDescriptorSetInputAttachments,
                        VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK => super::features::INLINE_BLOCK_SIZE,
                        _ => 500_000,
                    };
                    let others: u32 = l.bindings.iter().filter(|o| o.ty == b.ty && o.binding != b.binding).map(|o| o.count).sum();
                    Some(cap.saturating_sub(others))
                })
                .unwrap_or(0);
        }
    }
}

pub unsafe extern "system" fn vkCreateDescriptorPool(
    device: VkDevice,
    pCreateInfo: *const VkDescriptorPoolCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pDescriptorPool: *mut VkDescriptorPool,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        put(pDescriptorPool, DescriptorPool::from_create_info(&*pCreateInfo).into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyDescriptorPool(device: VkDevice, descriptorPool: VkDescriptorPool, pAllocator: *const VkAllocationCallbacks) {
    // SAFETY: a handle made by vkCreateDescriptorPool.
    unsafe { DescriptorPool::destroy_vk(descriptorPool) }
}

pub unsafe extern "system" fn vkResetDescriptorPool(device: VkDevice, descriptorPool: VkDescriptorPool, flags: VkDescriptorPoolResetFlags) -> VkResult {
    // SAFETY: a live pool handle.
    unsafe { DescriptorPool::from_vk(descriptorPool).reset() };
    VK_SUCCESS
}

pub unsafe extern "system" fn vkAllocateDescriptorSets(
    device: VkDevice,
    pAllocateInfo: *const VkDescriptorSetAllocateInfo,
    pDescriptorSets: *mut VkDescriptorSet,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let dev = device_of(device);
        let i = &*pAllocateInfo;
        let pool = DescriptorPool::from_vk(i.descriptorPool);
        let layouts = slice(i.pSetLayouts, i.descriptorSetCount);
        // (The count of each set's variable-count binding.)
        let variable = find::<VkDescriptorSetVariableDescriptorCountAllocateInfo>(i.pNext).map(|v| slice(v.pDescriptorCounts, v.descriptorSetCount));
        let mut done = 0;
        let mut failure = VK_SUCCESS;
        for (n, &l) in layouts.iter().enumerate() {
            match pool.allocate(dev, &DescriptorSetLayout::arc_from_vk(l), variable.and_then(|v| v.get(n).copied())) {
                Ok(s) => {
                    pDescriptorSets.add(n).write(s);
                    done += 1;
                }
                Err(e) => {
                    failure = e;
                    break;
                }
            }
        }
        if failure != VK_SUCCESS {
            for n in 0..layouts.len() {
                if n < done {
                    pool.free(pDescriptorSets.add(n).read());
                }
                pDescriptorSets.add(n).write(VkDescriptorSet(0));
            }
        }
        failure
    }
}

pub unsafe extern "system" fn vkFreeDescriptorSets(
    device: VkDevice,
    descriptorPool: VkDescriptorPool,
    descriptorSetCount: u32,
    pDescriptorSets: *const VkDescriptorSet,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let pool = DescriptorPool::from_vk(descriptorPool);
        for &s in slice(pDescriptorSets, descriptorSetCount) {
            pool.free(s);
        }
    }
    VK_SUCCESS
}

pub unsafe extern "system" fn vkUpdateDescriptorSets(
    device: VkDevice,
    descriptorWriteCount: u32,
    pDescriptorWrites: *const VkWriteDescriptorSet,
    descriptorCopyCount: u32,
    pDescriptorCopies: *const VkCopyDescriptorSet,
) {
    // SAFETY: valid arrays of valid structures.
    unsafe { update_sets(slice(pDescriptorWrites, descriptorWriteCount), slice(pDescriptorCopies, descriptorCopyCount)) }
}

/// `VkDescriptorUpdateTemplate`: where in an application block each descriptor lives.
pub struct UpdateTemplate {
    entries: Vec<VkDescriptorUpdateTemplateEntry>,
    /// For push descriptor templates: the bind point and set number they are for.
    pub push: Option<(VkPipelineBindPoint, u32)>,
}

impl UpdateTemplate {
    /// The writes to `set` that the data block `data` describes.
    ///
    /// # Safety
    /// `data` must hold what the template describes.
    ///
    /// The second and third lists hold the inline uniform block and tensor structures the writes chain to: keep them alive while
    /// the writes are used.
    pub unsafe fn writes(&self, set: VkDescriptorSet, data: *const c_void) -> (Vec<VkWriteDescriptorSet>, Vec<Box<VkWriteDescriptorSetInlineUniformBlock>>, Vec<Box<VkWriteDescriptorSetTensorARM>>) {
        let mut writes = Vec::new();
        let mut inline = Vec::new();
        let mut tensors = Vec::new();
        for e in &self.entries {
            if e.descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK {
                // The count is a number of bytes, starting at `offset` of the data block.
                // SAFETY: a zeroed write is a valid starting point; the data block holds the bytes.
                let mut w: VkWriteDescriptorSet = unsafe { core::mem::zeroed() };
                let mut block: Box<VkWriteDescriptorSetInlineUniformBlock> = Box::new(unsafe { core::mem::zeroed() });
                block.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK;
                block.dataSize = e.descriptorCount;
                block.pData = unsafe { (data as *const u8).add(e.offset) } as *const c_void;
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.pNext = &*block as *const _ as *const c_void;
                w.dstSet = set;
                w.dstBinding = e.dstBinding;
                w.dstArrayElement = e.dstArrayElement;
                w.descriptorCount = e.descriptorCount;
                w.descriptorType = e.descriptorType;
                inline.push(block);
                writes.push(w);
                continue;
            }
            for j in 0..e.descriptorCount {
                // SAFETY: per the contract above.
                let p = unsafe { (data as *const u8).add(e.offset + j as usize * e.stride) };
                // SAFETY: a zeroed write is a valid starting point (null pointers, zero counts).
                let mut w: VkWriteDescriptorSet = unsafe { core::mem::zeroed() };
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstSet = set;
                w.dstBinding = e.dstBinding;
                w.dstArrayElement = e.dstArrayElement + j;
                w.descriptorCount = 1;
                w.descriptorType = e.descriptorType;
                match e.descriptorType {
                    VK_DESCRIPTOR_TYPE_SAMPLER
                    | VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                    | VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                    | VK_DESCRIPTOR_TYPE_SAMPLE_WEIGHT_IMAGE_QCOM
                    | VK_DESCRIPTOR_TYPE_BLOCK_MATCH_IMAGE_QCOM
                    | VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                    | VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT => w.pImageInfo = p as *const VkDescriptorImageInfo,
                    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                    | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
                    | VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                    | VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC => w.pBufferInfo = p as *const VkDescriptorBufferInfo,
                    VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER | VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER => w.pTexelBufferView = p as *const VkBufferView,
                    VK_DESCRIPTOR_TYPE_TENSOR_ARM => {
                        // The views are chained: the data holds the handle of one.
                        // SAFETY: a zeroed structure is a valid starting point.
                        let mut t: Box<VkWriteDescriptorSetTensorARM> = Box::new(unsafe { core::mem::zeroed() });
                        t.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM;
                        t.tensorViewCount = 1;
                        t.pTensorViews = p as *const VkTensorViewARM;
                        w.pNext = &*t as *const _ as *const c_void;
                        tensors.push(t);
                    }
                    _ => continue,
                }
                writes.push(w);
            }
        }
        (writes, inline, tensors)
    }
}

np_handle!(UpdateTemplate, VkDescriptorUpdateTemplate);

pub unsafe extern "system" fn vkCreateDescriptorUpdateTemplate(
    device: VkDevice,
    pCreateInfo: *const VkDescriptorUpdateTemplateCreateInfo,
    pAllocator: *const VkAllocationCallbacks,
    pDescriptorUpdateTemplate: *mut VkDescriptorUpdateTemplate,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let ci = &*pCreateInfo;
        let push = match ci.templateType {
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET => None,
            VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS => Some((ci.pipelineBindPoint, ci.set)),
            _ => return VK_ERROR_FEATURE_NOT_PRESENT,
        };
        let t = UpdateTemplate { entries: slice(ci.pDescriptorUpdateEntries, ci.descriptorUpdateEntryCount).to_vec(), push };
        put(pDescriptorUpdateTemplate, Arc::new(t).into_vk());
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkDestroyDescriptorUpdateTemplate(
    device: VkDevice,
    descriptorUpdateTemplate: VkDescriptorUpdateTemplate,
    pAllocator: *const VkAllocationCallbacks,
) {
    // SAFETY: a handle made by vkCreateDescriptorUpdateTemplate.
    unsafe { UpdateTemplate::destroy_vk(descriptorUpdateTemplate) }
}

pub unsafe extern "system" fn vkUpdateDescriptorSetWithTemplate(
    device: VkDevice,
    descriptorSet: VkDescriptorSet,
    descriptorUpdateTemplate: VkDescriptorUpdateTemplate,
    pData: *const c_void,
) {
    // SAFETY: the data block holds what the template describes.
    unsafe {
        let t = UpdateTemplate::from_vk(descriptorUpdateTemplate);
        let (writes, _inline, _tensors) = t.writes(descriptorSet, pData);
        update_sets(&writes, &[]);
    }
}
