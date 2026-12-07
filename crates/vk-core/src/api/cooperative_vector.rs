//! `VK_NV_cooperative_vector` (see [`crate::coopvec`]): the conversion of a matrix between the layouts and the component types.

use vk_types::*;

use super::cmd_of;
use crate::command::Cmd;
use crate::coopvec::{convert, Conversion, Matrix};
use crate::util::slice;

/// The source and the destination matrix the info describes.
fn matrices(i: &VkConvertCooperativeVectorMatrixInfoNV) -> (Matrix, Matrix) {
    (
        Matrix { component: i.srcComponentType, rows: i.numRows, columns: i.numColumns, layout: i.srcLayout, stride: i.srcStride },
        Matrix { component: i.dstComponentType, rows: i.numRows, columns: i.numColumns, layout: i.dstLayout, stride: i.dstStride },
    )
}

pub unsafe extern "system" fn vkConvertCooperativeVectorMatrixNV(device: VkDevice, pInfo: *const VkConvertCooperativeVectorMatrixInfoNV) -> VkResult {
    // SAFETY: a valid info; the host addresses are the application's, `srcSize` and `*pDstSize` bytes long.
    unsafe {
        let i = &*pInfo;
        let (from, to) = matrices(i);
        let (Some(need), Some(_)) = (to.size(), from.size()) else { return VK_ERROR_FORMAT_NOT_SUPPORTED };
        if i.dstData.hostAddress.is_null() {
            *i.pDstSize = need;
            return VK_SUCCESS;
        }
        if *i.pDstSize < need {
            return VK_INCOMPLETE;
        }
        let src = if i.srcData.hostAddress.is_null() { &[][..] } else { std::slice::from_raw_parts(i.srcData.hostAddress.cast::<u8>(), i.srcSize) };
        let Some(out) = convert(src, &from, &to) else { return VK_ERROR_FORMAT_NOT_SUPPORTED };
        std::ptr::copy_nonoverlapping(out.as_ptr(), i.dstData.hostAddress.cast::<u8>(), out.len());
        *i.pDstSize = need;
        VK_SUCCESS
    }
}

pub unsafe extern "system" fn vkCmdConvertCooperativeVectorMatrixNV(
    commandBuffer: VkCommandBuffer,
    infoCount: u32,
    pInfos: *const VkConvertCooperativeVectorMatrixInfoNV,
) {
    // SAFETY: a valid command buffer; the infos are `infoCount` long, their addresses device addresses.
    unsafe {
        let conversions = slice(pInfos, infoCount)
            .iter()
            .map(|i| {
                let (from, to) = matrices(i);
                Conversion {
                    src_address: i.srcData.deviceAddress,
                    src_size: i.srcSize as u64,
                    dst_address: i.dstData.deviceAddress,
                    dst_size: if i.pDstSize.is_null() { 0 } else { *i.pDstSize as u64 },
                    from,
                    to,
                }
            })
            .collect();
        cmd_of(commandBuffer).record(Cmd::ConvertCooperativeVectorMatrix { conversions });
    }
}
