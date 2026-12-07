//! Tests of `residencyNonResidentStrict`: what the GPU writes to the parts of a sparse resource that are not bound is cleared
//! at the next synchronization point, and a part that is unbound is cleared.

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::memory::DeviceMemory;
    use crate::sparse_bind::{BlockBind, RangeBind, SparseOp};
    use gpu::testing::NullAdapter;

    const PAGE: u64 = 65536;

    fn sparse_buffer(dev: &Arc<Device>) -> Arc<Buffer> {
        Buffer::with_flags(dev, 4 * PAGE, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT).unwrap()
    }

    fn bind_to(buffer: &Arc<Buffer>, page: u64, memory: Option<&Arc<DeviceMemory>>) -> SparseOp {
        SparseOp::Buffer(buffer.clone(), vec![RangeBind { resource_offset: page * PAGE, size: PAGE, memory: memory.cloned(), memory_offset: 0 }])
    }

    fn run_sparse(dev: &Arc<Device>, ops: &[SparseOp], cmds: &[Cmd]) {
        let mut stream = lock(&dev.stream);
        let mut ex = Exec::new(dev, &mut stream);
        for op in ops {
            ex.sparse_bind(op);
        }
        ex.run(cmds);
        ex.finish();
        stream.flush();
    }

    /// The `(offset, size)` of the buffer clears of the submissions.
    fn clears(null: &NullAdapter) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = null
            .submitted()
            .iter()
            .flat_map(|l| l.commands.iter())
            .filter_map(|c| match c {
                Command::ClearBuffer { offset, size, .. } => Some((*offset, size.unwrap_or(0))),
                _ => None,
            })
            .collect();
        out.sort();
        out
    }

    #[test]
    fn synchronization_points_do_not_make_the_webgpu_buffers_of_sparse_buffers_nothing_used() {
        let (dev, null) = crate::testutil::test_device_null();
        let buffer = sparse_buffer(&dev);
        run_sparse(&dev, &[], &[Cmd::Barrier]);
        let made = null.created_buffers().len();
        run_sparse(&dev, &[], &[Cmd::Barrier, Cmd::Barrier]);
        assert!(!buffer.has_gpu());
        assert_eq!(null.created_buffers().len(), made);
        // A command that writes it does.
        run_sparse(&dev, &[], &[Cmd::FillBuffer { buffer: buffer.clone(), offset: 0, size: VK_WHOLE_SIZE, data: 0x01010101 }, Cmd::Barrier]);
        assert!(buffer.has_gpu());
        assert_eq!(null.created_buffers().len(), made + 1);
    }

    #[test]
    fn what_is_written_to_unbound_pages_is_cleared_at_the_barrier() {
        let (dev, null) = crate::testutil::test_device_null();
        let buffer = sparse_buffer(&dev);
        let memory = DeviceMemory::new(PAGE, 0);
        run_sparse(&dev, &[bind_to(&buffer, 1, Some(&memory))], &[]);
        null.clear_submitted();
        // The whole buffer is written (with a pattern: a zero fill is a clear itself), and a barrier follows.
        run_sparse(&dev, &[], &[Cmd::FillBuffer { buffer: buffer.clone(), offset: 0, size: VK_WHOLE_SIZE, data: 0x01010101 }, Cmd::Barrier]);
        // Page 1 is bound: the clears are the pages around it.
        assert_eq!(clears(&null), vec![(0, PAGE), (2 * PAGE, 2 * PAGE)]);
    }

    #[test]
    fn a_write_to_a_bound_page_keeps_its_data() {
        let (dev, null) = crate::testutil::test_device_null();
        let buffer = sparse_buffer(&dev);
        let memory = DeviceMemory::new(PAGE, 0);
        run_sparse(&dev, &[bind_to(&buffer, 1, Some(&memory))], &[]);
        null.clear_submitted();
        run_sparse(&dev, &[], &[Cmd::FillBuffer { buffer: buffer.clone(), offset: PAGE, size: PAGE, data: 0x01010101 }, Cmd::Barrier]);
        assert!(clears(&null).is_empty());
    }

    #[test]
    fn unbinding_a_page_clears_it() {
        let (dev, null) = crate::testutil::test_device_null();
        let buffer = sparse_buffer(&dev);
        let memory = DeviceMemory::new(PAGE, 0);
        run_sparse(&dev, &[bind_to(&buffer, 2, Some(&memory))], &[]);
        null.clear_submitted();
        run_sparse(&dev, &[bind_to(&buffer, 2, None)], &[]);
        assert_eq!(clears(&null), vec![(2 * PAGE, PAGE)]);
    }

    #[test]
    fn a_buffer_that_is_bound_everywhere_discards_nothing() {
        let (dev, null) = crate::testutil::test_device_null();
        let buffer = sparse_buffer(&dev);
        let memory = DeviceMemory::new(4 * PAGE, 0);
        run_sparse(&dev, &[SparseOp::Buffer(buffer.clone(), vec![RangeBind { resource_offset: 0, size: 4 * PAGE, memory: Some(memory), memory_offset: 0 }])], &[]);
        null.clear_submitted();
        run_sparse(&dev, &[], &[Cmd::FillBuffer { buffer: buffer.clone(), offset: 0, size: VK_WHOLE_SIZE, data: 0x01010101 }, Cmd::Barrier]);
        assert!(clears(&null).is_empty());
    }

    fn sparse_image(dev: &Arc<Device>) -> Arc<Image> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        // (Blocks of 128 x 128 texels: two by two.)
        ci.extent = VkExtent3D { width: 256, height: 256, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        Image::new(dev, &ci).unwrap()
    }

    fn bind_block(image: &Arc<Image>, x: i32, y: i32, memory: Option<&Arc<DeviceMemory>>) -> SparseOp {
        SparseOp::ImageBlocks(
            image.clone(),
            vec![BlockBind {
                subresource: VkImageSubresource { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 0, arrayLayer: 0 },
                offset: VkOffset3D { x, y, z: 0 },
                extent: VkExtent3D { width: 128, height: 128, depth: 1 },
                memory: memory.cloned(),
                memory_offset: 0,
            }],
        )
    }

    fn copy_region(x: i32, y: i32, width: u32, height: u32) -> VkBufferImageCopy {
        VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 },
            imageOffset: VkOffset3D { x, y, z: 0 },
            imageExtent: VkExtent3D { width, height, depth: 1 },
        }
    }

    /// The `(x, y)` origins of the buffer-to-texture copies into `texture`.
    fn texture_writes(null: &NullAdapter, texture: gpu::TextureId) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = null
            .submitted()
            .iter()
            .flat_map(|l| l.commands.iter())
            .filter_map(|c| match c {
                Command::CopyBufferToTexture { dst, .. } if dst.texture == texture => Some((dst.origin.x, dst.origin.y)),
                _ => None,
            })
            .collect();
        out.sort();
        out
    }

    fn source(dev: &Arc<Device>) -> Arc<Buffer> {
        let b = Buffer::new(dev, 1 << 20, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT).unwrap();
        assert_eq!(b.bind(DeviceMemory::new(1 << 20, 1), 0), VK_SUCCESS);
        b
    }

    #[test]
    fn a_copy_over_unbound_blocks_is_followed_by_zeros_there() {
        let (dev, null) = crate::testutil::test_device_null();
        let image = sparse_image(&dev);
        let texture = image.tex().unwrap();
        let memory = DeviceMemory::new(PAGE, 0);
        run_sparse(&dev, &[bind_block(&image, 128, 0, Some(&memory))], &[]);
        null.clear_submitted();
        run_sparse(&dev, &[], &[Cmd::CopyBufferToImage { src: source(&dev), dst: image.clone(), regions: vec![copy_region(0, 0, 256, 256)] }]);
        // The copy itself, then a zero copy into each of the three blocks that are not bound.
        let writes = texture_writes(&null, texture);
        assert_eq!(writes, vec![(0, 0), (0, 0), (0, 128), (128, 128)]);
    }

    #[test]
    fn a_copy_into_a_bound_block_writes_nothing_else() {
        let (dev, null) = crate::testutil::test_device_null();
        let image = sparse_image(&dev);
        let texture = image.tex().unwrap();
        let memory = DeviceMemory::new(PAGE, 0);
        run_sparse(&dev, &[bind_block(&image, 128, 0, Some(&memory))], &[]);
        null.clear_submitted();
        run_sparse(&dev, &[], &[Cmd::CopyBufferToImage { src: source(&dev), dst: image.clone(), regions: vec![copy_region(128, 0, 128, 128)] }]);
        assert_eq!(texture_writes(&null, texture), vec![(128, 0)]);
    }

    /// A multisampled sparse image of 256 x 256 texels.
    fn multisampled_sparse_image(dev: &Arc<Device>, samples: VkSampleCountFlagBits) -> Arc<Image> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = VkExtent3D { width: 256, height: 256, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = samples;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        Image::new(dev, &ci).unwrap()
    }

    #[test]
    fn a_multisampled_image_is_zeroed_in_every_sample_where_it_is_not_bound() {
        let (dev, null) = crate::testutil::test_device_null();
        let image = multisampled_sparse_image(&dev, VK_SAMPLE_COUNT_4_BIT);
        let texture = image.tex().unwrap();
        let g = image.sparse_layout().unwrap().aspects[0].granularity;
        let memory = DeviceMemory::new(PAGE, 0);
        let bind = SparseOp::ImageBlocks(
            image.clone(),
            vec![BlockBind {
                subresource: VkImageSubresource { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 0, arrayLayer: 0 },
                offset: VkOffset3D { x: 0, y: 0, z: 0 },
                extent: g,
                memory: Some(memory),
                memory_offset: 0,
            }],
        );
        run_sparse(&dev, &[bind], &[]);
        null.clear_submitted();
        let range = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
        let color = VkClearColorValue { float32: [1.0; 4] };
        run_sparse(&dev, &[], &[Cmd::ClearColorImage { image: image.clone(), color, ranges: vec![range] }]);
        // The texels outside the bound block, in the layer each of the four samples is.
        let mut zeroed: Vec<(u32, u32, u32)> = null
            .submitted()
            .iter()
            .flat_map(|l| l.commands.iter())
            .filter_map(|c| match c {
                Command::CopyBufferToTexture { dst, .. } if dst.texture == texture => Some((dst.origin.x, dst.origin.y, dst.origin.z)),
                _ => None,
            })
            .collect();
        zeroed.sort();
        assert!(!zeroed.is_empty());
        for sample in 0..4 {
            assert!(zeroed.iter().any(|&(_, _, z)| z == sample), "sample {sample} was not zeroed");
        }
        // (Nothing of the bound block is zeroed.)
        assert!(zeroed.iter().all(|&(x, y, _)| x >= g.width || y >= g.height), "{zeroed:?}");
        // And the shader is told the bound block is the only one resident in every sample layer.
        let view = ImageView::new(&image, &VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            image: image.clone().into_vk(),
            viewType: VK_IMAGE_VIEW_TYPE_2D,
            format: VK_FORMAT_R8G8B8A8_UNORM,
            subresourceRange: range,
            ..unsafe { core::mem::zeroed() }
        })
        .unwrap();
        let words = view.residency_words();
        assert_eq!(words[11], 4, "a page of z for each sample: {words:?}");
    }

    /// A sparse image whose levels are all in the mip tail, and the tail is two blocks.
    fn tail_image(dev: &Arc<Device>) -> Arc<Image> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = VkExtent3D { width: 256, height: 64, depth: 1 };
        ci.mipLevels = 4;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        Image::new(dev, &ci).unwrap()
    }

    fn bind_chunk(image: &Arc<Image>, chunk: u64, memory: &Arc<DeviceMemory>) -> SparseOp {
        SparseOp::ImageOpaque(image.clone(), vec![RangeBind { resource_offset: chunk * PAGE, size: PAGE, memory: Some(memory.clone()), memory_offset: 0 }])
    }

    #[test]
    fn a_mip_tail_bound_a_chunk_at_a_time_is_bound() {
        let (dev, null) = crate::testutil::test_device_null();
        let image = tail_image(&dev);
        assert_eq!(image.requirements().size, 2 * PAGE);
        let texture = image.tex().unwrap();
        let copy = |dev: &Arc<Device>| [Cmd::CopyBufferToImage { src: source(dev), dst: image.clone(), regions: vec![copy_region(0, 0, 256, 64)] }];
        // Nothing is bound yet: the copy is followed by zeros.
        run_sparse(&dev, &[], &copy(&dev));
        assert_eq!(texture_writes(&null, texture), vec![(0, 0), (0, 0)]);
        // The first chunk of the tail binds it (the rest of it is bound the way the CTS does, one alignment after the other).
        let (first, second) = (DeviceMemory::new(PAGE, 0), DeviceMemory::new(PAGE, 0));
        run_sparse(&dev, &[bind_chunk(&image, 0, &first), bind_chunk(&image, 1, &second)], &[]);
        null.clear_submitted();
        run_sparse(&dev, &[], &copy(&dev));
        assert_eq!(texture_writes(&null, texture), vec![(0, 0)]);
    }

    /// A sparse image of three planes: a block for the first, a mip tail for each of the others.
    fn planar_image(dev: &Arc<Device>) -> Arc<Image> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM;
        ci.extent = VkExtent3D { width: 256, height: 256, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        Image::new(dev, &ci).unwrap()
    }

    #[test]
    fn the_opaque_range_of_a_planar_image_is_the_ranges_of_its_planes() {
        let (dev, _null) = crate::testutil::test_device_null();
        let image = planar_image(&dev);
        assert_eq!(image.requirements().size, 3 * PAGE);
        let memory = DeviceMemory::new(3 * PAGE, 0);
        // The chunk of the second plane: only that plane is bound.
        run_sparse(&dev, &[SparseOp::ImageOpaque(image.clone(), vec![RangeBind { resource_offset: PAGE, size: PAGE, memory: Some(memory.clone()), memory_offset: 0 }])], &[]);
        assert_eq!(image.planes.iter().map(|p| p.sparse_segs().len()).collect::<Vec<_>>(), vec![0, 1, 0]);
        assert_eq!(image.planes.iter().map(|p| p.has_unbound_parts()).collect::<Vec<_>>(), vec![true, false, true]);
        // All of it in one bind.
        run_sparse(&dev, &[SparseOp::ImageOpaque(image.clone(), vec![RangeBind { resource_offset: 0, size: 3 * PAGE, memory: Some(memory.clone()), memory_offset: 0 }])], &[]);
        assert!(image.planes.iter().all(|p| p.sparse_segs().len() == 1 && !p.has_unbound_parts()));
    }

    #[test]
    fn a_block_of_a_plane_aspect_is_a_block_of_the_plane() {
        let (dev, _null) = crate::testutil::test_device_null();
        let image = planar_image(&dev);
        let memory = DeviceMemory::new(PAGE, 0);
        let bind = BlockBind {
            subresource: VkImageSubresource { aspectMask: VK_IMAGE_ASPECT_PLANE_0_BIT, mipLevel: 0, arrayLayer: 0 },
            offset: VkOffset3D { x: 0, y: 0, z: 0 },
            extent: VkExtent3D { width: 256, height: 256, depth: 1 },
            memory: Some(memory),
            memory_offset: 0,
        };
        run_sparse(&dev, &[SparseOp::ImageBlocks(image.clone(), vec![bind])], &[]);
        assert_eq!(image.planes.iter().map(|p| p.has_unbound_parts()).collect::<Vec<_>>(), vec![false, true, true]);
        assert!(matches!(image.planes[0].sparse_segs()[0].part, crate::sparse_bind::ImagePart::Block { aspect: VK_IMAGE_ASPECT_COLOR_BIT, .. }));
    }

    #[test]
    fn the_zero_buffers_do_not_keep_their_device_alive_once_it_is_destroyed() {
        let (dev, _null) = crate::testutil::test_device_null();
        let held = Arc::strong_count(&dev);
        assert!(dev.zero_source(PAGE).is_some());
        // (The buffer names its device.)
        assert_eq!(Arc::strong_count(&dev), held + 1);
        dev.release_zero_sources();
        assert_eq!(Arc::strong_count(&dev), held);
    }

    /// The offsets and sizes of the buffer-to-buffer copies the submissions made into `buffer`.
    fn copies_into(null: &NullAdapter, buffer: &Arc<Buffer>) -> Vec<(u64, u64)> {
        let gpu = buffer.gpu().unwrap();
        let mut out: Vec<(u64, u64)> = null
            .submitted()
            .iter()
            .flat_map(|l| l.commands.iter())
            .filter_map(|c| match c {
                Command::CopyBufferToBuffer { dst, dst_offset, size, .. } if *dst == gpu => Some((*dst_offset, *size)),
                _ => None,
            })
            .collect();
        out.sort();
        out
    }

    #[test]
    fn a_destroyed_sparse_buffer_gives_back_its_address_even_while_something_holds_it() {
        let (dev, _null) = crate::testutil::test_device_null();
        let usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        let flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
        let first = Buffer::with_address(&dev, 256, usage, flags, None).unwrap();
        let address = first.device_address().unwrap();
        // (A command buffer that recorded the buffer holds it after vkDestroyBuffer.)
        let held = first.clone();
        first.release_sparse_address();
        let replay = Buffer::with_address(&dev, 256, usage, flags, Some(address)).unwrap();
        assert_eq!(replay.device_address(), Some(address));
        drop(held);
        // Dropping the old buffer did not give the range back a second time.
        assert_eq!(dev.resolve_address(address, 1).map(|(b, _)| b.id), Some(replay.id));
    }

    #[test]
    fn a_sparse_buffer_follows_the_host_visible_memory_bound_to_it() {
        let (dev, null) = crate::testutil::test_device_null();
        let buffer = sparse_buffer(&dev);
        let memory = DeviceMemory::new(PAGE, 1);
        let ptr = memory.map(0, VK_WHOLE_SIZE).unwrap();
        // SAFETY: the memory is mapped whole and is `PAGE` bytes long.
        unsafe { std::slice::from_raw_parts_mut(ptr, PAGE as usize) }.fill(0xAB);
        // Binding the page takes what the memory holds now.
        run_sparse(&dev, &[bind_to(&buffer, 1, Some(&memory))], &[]);
        assert!(copies_into(&null, &buffer).contains(&(PAGE, PAGE)));
        // One block of the memory changes: the next submission uploads that block of the buffer, and nothing else.
        null.clear_submitted();
        let block = crate::memory::BLOCK as u64;
        // SAFETY: as above.
        unsafe { *ptr.add(2 * block as usize + 5) = 0x11 };
        {
            let mut stream = lock(&dev.stream);
            dev.sync_host_writes(&mut stream);
            stream.flush();
        }
        let copies = copies_into(&null, &buffer);
        assert!(copies.contains(&(PAGE + 2 * block, block)), "{copies:?}");
        assert!(copies.iter().all(|&(at, size)| at >= PAGE && at + size <= 2 * PAGE), "{copies:?}");
        // What the GPU writes to the page goes to the memory (the null adapter reads zeros).
        buffer.mark_range_written(PAGE, PAGE);
        dev.sync_gpu_writes();
        assert_eq!(memory.with_shadow(0, 16, |d| d.to_vec()), Some(vec![0; 16]));
        assert_eq!(memory.with_shadow(2 * block + 5, 1, |d| d[0]), Some(0));
    }

    /// A planar sparse image with all its levels, bound the way the mip residency test of the CTS binds it: the levels above the tail of every
    /// plane whole (one bind each), the tails by their opaque ranges. Copies to every plane and level then keep their data.
    fn fully_bound_planar(format: VkFormat, width: u32, height: u32, levels: u32) -> usize {
        let (dev, null) = crate::testutil::test_device_null();
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = VkExtent3D { width, height, depth: 1 };
        ci.mipLevels = levels;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let image = Image::new(&dev, &ci).unwrap();
        let p = image.info.planar.unwrap();
        let planes = crate::sparse::plane_layouts(&image.info, ci.extent, levels, 1).unwrap();
        let mut blocks = Vec::new();
        let mut tails = Vec::new();
        let mut copies = Vec::new();
        for (i, layout) in planes.iter().enumerate() {
            let req = layout.requirements();
            let aspect = crate::ycbcr::Planar::plane_aspect(i as u32);
            let extent = p.plane_extent(i as u32, width, height);
            for mip in 0..levels {
                let level = VkExtent3D { width: (extent.0 >> mip).max(1), height: (extent.1 >> mip).max(1), depth: 1 };
                if mip < req.imageMipTailFirstLod {
                    blocks.push(BlockBind {
                        subresource: VkImageSubresource { aspectMask: aspect, mipLevel: mip, arrayLayer: 0 },
                        offset: VkOffset3D { x: 0, y: 0, z: 0 },
                        extent: level,
                        memory: Some(DeviceMemory::new(4 * PAGE, 0)),
                        memory_offset: 0,
                    });
                }
                copies.push(VkBufferImageCopy {
                    bufferOffset: 0,
                    bufferRowLength: 0,
                    bufferImageHeight: 0,
                    imageSubresource: VkImageSubresourceLayers { aspectMask: aspect, mipLevel: mip, baseArrayLayer: 0, layerCount: 1 },
                    imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
                    imageExtent: level,
                });
            }
            if req.imageMipTailFirstLod < levels {
                tails.push(RangeBind { resource_offset: req.imageMipTailOffset, size: req.imageMipTailSize, memory: Some(DeviceMemory::new(req.imageMipTailSize, 0)), memory_offset: 0 });
            }
        }
        run_sparse(&dev, &[SparseOp::ImageBlocks(image.clone(), blocks), SparseOp::ImageOpaque(image.clone(), tails)], &[]);
        null.clear_submitted();
        let n = copies.len();
        run_sparse(&dev, &[], &[Cmd::CopyBufferToImage { src: source(&dev), dst: image.clone(), regions: copies }, Cmd::Barrier]);
        let writes: usize = image.planes.iter().map(|plane| texture_writes(&null, plane.tex().unwrap()).len()).sum();
        // One write per copy, none of the zeros of a part that is not bound.
        writes.saturating_sub(n)
    }

    #[test]
    fn a_planar_image_bound_whole_keeps_what_is_copied_to_it() {
        for (format, w, h) in [(VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM, 512u32, 256u32), (VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM, 512, 256), (VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM, 1024, 128), (VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM, 1024, 128)] {
            let levels = 32 - u32::max(w, h).leading_zeros();
            assert_eq!(fully_bound_planar(format, w, h, levels), 0, "format {format} {w}x{h}");
        }
    }

    #[test]
    fn unbinding_a_block_zeros_it() {
        let (dev, null) = crate::testutil::test_device_null();
        let image = sparse_image(&dev);
        let texture = image.tex().unwrap();
        let memory = DeviceMemory::new(PAGE, 0);
        run_sparse(&dev, &[bind_block(&image, 0, 128, Some(&memory))], &[]);
        null.clear_submitted();
        run_sparse(&dev, &[bind_block(&image, 0, 128, None)], &[]);
        assert_eq!(texture_writes(&null, texture), vec![(0, 128)]);
    }
}
