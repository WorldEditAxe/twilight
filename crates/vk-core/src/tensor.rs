//! Tensors (`VK_ARM_tensors`): N-dimensional arrays of one-component elements that shaders read and write with `OpTensorReadARM` and
//! `OpTensorWriteARM`.
//!
//! WebGPU has no such resource. A [`Tensor`] is a shape (the dimensions and the byte strides) around a buffer of its own, which binds to
//! the tensor's memory like any buffer: the memory is host-mappable, aliases other resources and is synchronized with the application
//! exactly as theirs. The translated shaders address the elements as bytes of a storage block and read the shape from the state record of
//! the tensor view's descriptor ([`TensorView::record`]; `vk_shader::link` declares the words it holds).
//!
//! An optimally tiled tensor is packed like a linear one: the layout of its bytes is the implementation's to choose.

use std::sync::Arc;

use vk_shader::SAMPLER_STATE_BYTES;
use vk_types::*;

use crate::device::Device;
use crate::handle::np_handle;
use crate::memory::{DeviceMemory, PROTECTED_TYPE_BITS, UNPROTECTED_TYPE_BITS};
use crate::resource::{Buffer, Image};
use crate::util::diag;

/// The most dimensions a tensor has (the state record holds six dimensions and six strides).
pub const MAX_RANK: usize = 6;

/// The most elements one shader access (an array of elements) reads or writes.
pub const MAX_ACCESS_ELEMENTS: u32 = 256;

/// The most bytes one shader access reads or writes (the widest element is 8 bytes).
pub const MAX_ACCESS_BYTES: u32 = MAX_ACCESS_ELEMENTS * 8;

/// Descriptors of storage tensors a set (and a stage) can have, with and without update after bind.
pub const MAX_DESCRIPTORS: u32 = 500_000;

/// The storage tensors a stage (and a descriptor set) can have, with and without update after bind. WebGPU has a handful of storage buffers
/// in a stage and a tensor is one, so a pipeline whose stage has more tensors than are left next to its other buffers binds them as one
/// pool (`vk_shader::Robust::pooled_tensors`); each takes two of the pipeline's state records (its shape's and the place in the pool), of the
/// `MAX_STATE_RECORDS` there are, so this many in every stage leave room for the other descriptors.
pub const MAX_STAGE_TENSORS: u32 = 32;

/// Whether every pipeline pools its tensors, however few they are (the environment has `VK_TWILIGHT_POOL_TENSORS`): to run the tensor tests
/// of the CTS through the pool.
pub fn pool_always() -> bool {
    std::env::var_os("VK_TWILIGHT_POOL_TENSORS").is_some()
}

/// The bytes of an element of a tensor of format `format`; None for a format a tensor cannot have.
pub fn element_bytes(format: VkFormat) -> Option<u64> {
    Some(match format {
        VK_FORMAT_R8_UINT | VK_FORMAT_R8_SINT | VK_FORMAT_R8_BOOL_ARM | VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM | VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM => 1,
        VK_FORMAT_R16_UINT | VK_FORMAT_R16_SINT | VK_FORMAT_R16_SFLOAT | VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM => 2,
        VK_FORMAT_R32_UINT | VK_FORMAT_R32_SINT | VK_FORMAT_R32_SFLOAT => 4,
        VK_FORMAT_R64_UINT | VK_FORMAT_R64_SINT => 8,
        _ => return None,
    })
}

/// The largest size in bytes of a tensor, for a device whose storage buffer bindings are `storage_range` bytes at most: the shaders
/// address the bytes with 32-bit signed arithmetic.
pub fn max_size(storage_range: u64) -> u64 {
    storage_range.min(i32::MAX as u64)
}

/// The dimensions and byte strides of a tensor, and the bytes it occupies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub dims: Vec<u64>,
    /// Bytes between neighbours along each dimension; the last is the element size.
    pub strides: Vec<u64>,
    /// Bytes of an element.
    pub element: u64,
    /// Bytes of memory the tensor needs (`strides[0] * dims[0]`).
    pub size: u64,
}

impl Shape {
    /// The shape `desc` describes (no strides: a packed tensor), or the result a failing `vkCreateTensorARM` gives.
    ///
    /// # Safety
    /// `desc` must be a valid description whose arrays have `dimensionCount` entries.
    pub unsafe fn from_description(desc: &VkTensorDescriptionARM, max_size: u64) -> Result<Shape, VkResult> {
        if !matches!(desc.tiling, VK_TENSOR_TILING_LINEAR_ARM | VK_TENSOR_TILING_OPTIMAL_ARM) {
            diag(&format!("tensor tiling {} is not supported", desc.tiling));
            return Err(VK_ERROR_FEATURE_NOT_PRESENT);
        }
        let element = element_bytes(desc.format).ok_or_else(|| {
            diag(&format!("tensors of format {} are not supported", desc.format));
            VK_ERROR_FORMAT_NOT_SUPPORTED
        })?;
        let rank = desc.dimensionCount as usize;
        if rank == 0 || rank > MAX_RANK || desc.pDimensions.is_null() {
            diag(&format!("a tensor has 1 to {MAX_RANK} dimensions, not {rank}"));
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        // SAFETY: `dimensionCount` dimensions.
        let dims: Vec<u64> = unsafe { crate::util::slice(desc.pDimensions, desc.dimensionCount) }.iter().map(|&d| d.max(0) as u64).collect();
        if dims.iter().any(|&d| d == 0 || d > max_size) {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        let mut packed = vec![element; rank];
        for i in (0..rank - 1).rev() {
            packed[i] = packed[i + 1].checked_mul(dims[i + 1]).ok_or(VK_ERROR_OUT_OF_DEVICE_MEMORY)?;
        }
        let strides = if desc.pStrides.is_null() {
            packed
        } else {
            if desc.tiling != VK_TENSOR_TILING_LINEAR_ARM {
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            }
            // SAFETY: `dimensionCount` strides.
            let given: Vec<u64> = unsafe { crate::util::slice(desc.pStrides, desc.dimensionCount) }.iter().map(|&s| s.max(0) as u64).collect();
            // (The last is the element, the others multiples of it that leave room for the dimension after.)
            if given[rank - 1] != element || given.iter().any(|s| s % element != 0) || (0..rank - 1).any(|i| given[i] < given[i + 1].saturating_mul(dims[i + 1])) {
                diag("the strides of a tensor must be multiples of the element size, the last equal to it, and hold the dimensions after");
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            }
            given
        };
        let size = strides[0].checked_mul(dims[0]).ok_or(VK_ERROR_OUT_OF_DEVICE_MEMORY)?;
        if size > max_size || strides[0] > max_size {
            return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY);
        }
        Ok(Shape { dims, strides, element, size })
    }

    /// The elements of the tensor.
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// The runs of bytes that copying the box of `extent` elements at `src_offset` of a tensor of this shape to `dst_offset` of one of
    /// shape `dst` moves, as `(source byte, destination byte, bytes)`: one run per row of the last dimension, which is contiguous in both.
    pub fn copy_runs(&self, dst: &Shape, src_offset: &[u64], dst_offset: &[u64], extent: &[u64]) -> Vec<(u64, u64, u64)> {
        let rank = self.dims.len();
        if dst.dims.len() != rank || src_offset.len() != rank || dst_offset.len() != rank || extent.len() != rank || extent.contains(&0) {
            return Vec::new();
        }
        let run = extent[rank - 1] * self.element;
        let rows: u64 = extent[..rank - 1].iter().product();
        let at = |shape: &Shape, offset: &[u64], row: u64| -> u64 {
            let mut rest = row;
            let mut byte = offset[rank - 1] * shape.element;
            for d in (0..rank - 1).rev() {
                byte += (offset[d] + rest % extent[d]) * shape.strides[d];
                rest /= extent[d];
            }
            byte
        };
        (0..rows).map(|row| (at(self, src_offset, row), at(dst, dst_offset, row), run)).collect()
    }
}

pub struct Tensor {
    pub dev: Arc<Device>,
    pub id: u64,
    pub flags: VkTensorCreateFlagsARM,
    pub usage: VkTensorUsageFlagsARM,
    pub tiling: VkTensorTilingARM,
    pub format: VkFormat,
    pub shape: Shape,
    /// The buffer that holds the elements: it binds to the tensor's memory.
    buffer: Arc<Buffer>,
    /// The packed buffer of the image bound to the same bytes (see [`Tensor::image_backing`]).
    image_backing: std::sync::Mutex<Option<Arc<Buffer>>>,
}

np_handle!(Tensor, VkTensorARM);

impl Tensor {
    /// # Safety
    /// `ci` must be a valid create info with a valid description.
    pub unsafe fn from_create_info(dev: &Arc<Device>, ci: &VkTensorCreateInfoARM) -> Result<Arc<Tensor>, VkResult> {
        // SAFETY: a valid description.
        let desc = unsafe { &*ci.pDescription };
        // SAFETY: per the contract above.
        let shape = unsafe { Shape::from_description(desc, max_size(dev.adapter.limits().max_storage_buffer_binding_size))? };
        let flags = if ci.flags & VK_TENSOR_CREATE_PROTECTED_BIT_ARM != 0 { VK_BUFFER_CREATE_PROTECTED_BIT } else { 0 };
        let usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        let buffer = Buffer::with_flags(dev, shape.size, usage, flags)?;
        Ok(Arc::new(Tensor { dev: dev.clone(), id: dev.next_id(), flags: ci.flags, usage: desc.usage, tiling: desc.tiling, format: desc.format, shape, buffer, image_backing: std::sync::Mutex::new(None) }))
    }

    /// What `vkGetTensorMemoryRequirementsARM` answers.
    pub fn requirements(&self) -> VkMemoryRequirements {
        self.buffer.requirements()
    }

    /// What `vkGetDeviceTensorMemoryRequirementsARM` answers for a tensor that would be made with `ci`.
    ///
    /// # Safety
    /// As for [`Tensor::from_create_info`].
    pub unsafe fn requirements_of(dev: &Arc<Device>, ci: &VkTensorCreateInfoARM) -> Result<VkMemoryRequirements, VkResult> {
        // SAFETY: per the contract above.
        let desc = unsafe { &*ci.pDescription };
        // SAFETY: as above.
        let shape = unsafe { Shape::from_description(desc, max_size(dev.adapter.limits().max_storage_buffer_binding_size))? };
        let bits = if ci.flags & VK_TENSOR_CREATE_PROTECTED_BIT_ARM != 0 { PROTECTED_TYPE_BITS } else { UNPROTECTED_TYPE_BITS };
        Ok(VkMemoryRequirements { size: shape.size.max(4).next_multiple_of(16), alignment: 256, memoryTypeBits: bits })
    }

    /// `vkBindTensorMemoryARM` of one tensor.
    pub fn bind(self: &Arc<Self>, memory: Arc<DeviceMemory>, offset: u64) -> VkResult {
        let r = crate::bda::bind_buffer(&self.buffer, memory.clone(), offset);
        if r == VK_SUCCESS {
            memory.add_tensor(self);
            for image in memory.images() {
                self.link_image(&image);
            }
        }
        r
    }

    /// A tensor bound to the first bytes of an image's memory aliases the image (`VK_IMAGE_TILING_LINEAR`, whose tensor has the image's
    /// pitches as strides, or an optimal one made for `VK_IMAGE_USAGE_TENSOR_ALIASING_BIT_ARM`, whose tensor is packed): both hold
    /// the texels row by row, as the image's backing buffer does. The execution of a command keeps the two buffers equal.
    pub fn link_image(&self, image: &Image) {
        let (Some(at), Some(backing)) = (image.memory_offset(), image.linear_backing()) else { return };
        if self.buffer.binding().is_some_and(|b| b.offset == at) {
            *crate::util::lock(&self.image_backing) = Some(backing.clone());
        }
    }

    /// The buffer that holds the texels of the image this tensor aliases, if it aliases one.
    pub fn image_backing(&self) -> Option<Arc<Buffer>> {
        crate::util::lock(&self.image_backing).clone()
    }

    /// The buffer that holds the elements.
    pub fn buffer(&self) -> &Arc<Buffer> {
        &self.buffer
    }
}

pub struct TensorView {
    pub dev: Arc<Device>,
    pub tensor: Arc<Tensor>,
    pub format: VkFormat,
}

np_handle!(TensorView, VkTensorViewARM);

impl TensorView {
    /// # Safety
    /// `ci` must be a valid create info naming a live tensor.
    pub unsafe fn from_create_info(dev: &Arc<Device>, ci: &VkTensorViewCreateInfoARM) -> Result<Arc<TensorView>, VkResult> {
        // SAFETY: a live tensor handle.
        let tensor = unsafe { Tensor::arc_from_vk(ci.tensor) };
        // (A view of another format is the tensor's only if it was made mutable, and it reads elements of the same size.)
        let fits = ci.format == tensor.format || (tensor.flags & VK_TENSOR_CREATE_MUTABLE_FORMAT_BIT_ARM != 0 && element_bytes(ci.format) == Some(tensor.shape.element));
        if !fits {
            diag(&format!("a view of format {} of a tensor of format {}", ci.format, tensor.format));
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        Ok(Arc::new(TensorView { dev: dev.clone(), tensor, format: ci.format }))
    }

    /// The state record of a descriptor of this view (a null one: [`TensorView::null_record`]): the dimensions (words 0 to 5), then the
    /// byte strides (words 6 to 11); the dimensions past the rank are 0.
    pub fn record(&self) -> [u8; SAMPLER_STATE_BYTES as usize] {
        let mut r = [0u8; SAMPLER_STATE_BYTES as usize];
        let s = &self.tensor.shape;
        for (i, (&d, &stride)) in s.dims.iter().zip(&s.strides).enumerate() {
            r[i * 4..i * 4 + 4].copy_from_slice(&(d as u32).to_le_bytes());
            r[24 + i * 4..28 + i * 4].copy_from_slice(&(stride as u32).to_le_bytes());
        }
        r
    }

    /// The record of a descriptor that holds no view: a tensor with no elements (reads give the out of bounds value, writes are dropped).
    pub fn null_record() -> [u8; SAMPLER_STATE_BYTES as usize] {
        [0u8; SAMPLER_STATE_BYTES as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(dims: &[u64], strides: &[u64], element: u64) -> Shape {
        Shape { dims: dims.to_vec(), strides: strides.to_vec(), element, size: strides[0] * dims[0] }
    }

    #[test]
    fn every_tensor_format_has_an_element_size() {
        assert_eq!(element_bytes(VK_FORMAT_R8_BOOL_ARM), Some(1));
        assert_eq!(element_bytes(VK_FORMAT_R16_SFLOAT_FPENCODING_BFLOAT16_ARM), Some(2));
        assert_eq!(element_bytes(VK_FORMAT_R64_SINT), Some(8));
        assert_eq!(element_bytes(VK_FORMAT_R8G8_UINT), None);
    }

    #[test]
    fn a_packed_description_has_row_major_strides() {
        let dims = [2i64, 3, 5];
        let d = VkTensorDescriptionARM {
            sType: VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
            pNext: std::ptr::null(),
            tiling: VK_TENSOR_TILING_OPTIMAL_ARM,
            format: VK_FORMAT_R16_UINT,
            dimensionCount: 3,
            pDimensions: dims.as_ptr(),
            pStrides: std::ptr::null(),
            usage: VK_TENSOR_USAGE_SHADER_BIT_ARM,
        };
        // SAFETY: three dimensions.
        let s = unsafe { Shape::from_description(&d, 1 << 20) }.unwrap();
        assert_eq!((s.elements(), s.size), (30, 60));
        assert_eq!(s.strides, vec![30, 10, 2]);
    }

    #[test]
    fn strides_must_leave_room_for_the_dimensions_after() {
        let dims = [2i64, 3];
        let ok = [24i64, 4];
        let short = [8i64, 4];
        let mut d = VkTensorDescriptionARM {
            sType: VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
            pNext: std::ptr::null(),
            tiling: VK_TENSOR_TILING_LINEAR_ARM,
            format: VK_FORMAT_R32_UINT,
            dimensionCount: 2,
            pDimensions: dims.as_ptr(),
            pStrides: ok.as_ptr(),
            usage: VK_TENSOR_USAGE_SHADER_BIT_ARM,
        };
        // SAFETY: two dimensions and strides.
        let s = unsafe { Shape::from_description(&d, 1 << 20) }.unwrap();
        assert_eq!(s.size, 48);
        assert_eq!(s.strides, vec![24, 4]);
        d.pStrides = short.as_ptr();
        // SAFETY: as above.
        assert!(unsafe { Shape::from_description(&d, 1 << 20) }.is_err());
    }

    #[test]
    fn copying_a_box_makes_one_run_per_row() {
        let a = shape(&[4, 8], &[8, 1], 1);
        let b = shape(&[3, 16], &[32, 2], 2);
        // 2 rows of 3 elements: element 1 of row 1 of `a` to element 4 of row 0 of `b`.
        let runs = a.copy_runs(&a, &[1, 1], &[0, 4], &[2, 3]);
        assert_eq!(runs, vec![(9, 4, 3), (17, 12, 3)]);
        let runs = b.copy_runs(&b, &[1, 2], &[0, 0], &[2, 5]);
        assert_eq!(runs, vec![(36, 0, 10), (68, 32, 10)]);
    }
}
