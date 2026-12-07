//! `VK_EXT_shader_object`.

use std::ffi::c_void;

use vk_types::*;

use super::{cmd_of, device_of, put};
use crate::command::Cmd;
use crate::shader_object::ShaderObject;
use crate::util::slice;

pub unsafe extern "system" fn vkCreateShadersEXT(
    device: VkDevice,
    createInfoCount: u32,
    pCreateInfos: *const VkShaderCreateInfoEXT,
    pAllocator: *const VkAllocationCallbacks,
    pShaders: *mut VkShaderEXT,
) -> VkResult {
    // SAFETY: valid handles and arrays.
    unsafe {
        let dev = device_of(device);
        let mut result = VK_SUCCESS;
        for (i, ci) in slice(pCreateInfos, createInfoCount).iter().enumerate() {
            match ShaderObject::create(dev, ci) {
                Ok(s) => put(pShaders.add(i), s.into_vk()),
                Err(e) => {
                    put(pShaders.add(i), VkShaderEXT(0));
                    if result == VK_SUCCESS {
                        result = e;
                    }
                }
            }
        }
        result
    }
}

pub unsafe extern "system" fn vkDestroyShaderEXT(device: VkDevice, shader: VkShaderEXT, pAllocator: *const VkAllocationCallbacks) {
    if shader.0 == 0 {
        return;
    }
    // SAFETY: a handle made by vkCreateShadersEXT.
    unsafe {
        let id = ShaderObject::from_vk(shader).id;
        crate::shader_object::forget(device_of(device), id);
        ShaderObject::destroy_vk(shader)
    }
}

pub unsafe extern "system" fn vkGetShaderBinaryDataEXT(device: VkDevice, shader: VkShaderEXT, pDataSize: *mut usize, pData: *mut c_void) -> VkResult {
    // SAFETY: a live shader and valid outputs.
    unsafe {
        let data = ShaderObject::from_vk(shader).binary();
        if pData.is_null() {
            *pDataSize = data.len();
            return VK_SUCCESS;
        }
        // Too small a buffer gets nothing.
        if *pDataSize < data.len() {
            *pDataSize = 0;
            return VK_INCOMPLETE;
        }
        std::ptr::copy_nonoverlapping(data.as_ptr(), pData as *mut u8, data.len());
        *pDataSize = data.len();
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkCmdBindShadersEXT(commandBuffer: VkCommandBuffer, stageCount: u32, pStages: *const VkShaderStageFlagBits, pShaders: *const VkShaderEXT) {
    // SAFETY: valid arrays; null or live shader handles.
    unsafe {
        let stages = slice(pStages, stageCount);
        let shaders = slice(pShaders, if pShaders.is_null() { 0 } else { stageCount });
        let list = stages
            .iter()
            .enumerate()
            .map(|(i, &stage)| (stage, shaders.get(i).filter(|h| h.0 != 0).map(|&h| crate::command::Held::handle(ShaderObject::from_vk(h)))))
            .collect();
        cmd_of(commandBuffer).record(Cmd::BindShaders(list));
    }
}
