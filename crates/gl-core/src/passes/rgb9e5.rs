//! GL_RGB9_E5 is stored as `rgb9e5ufloat`, which WebGPU can neither render to nor store to: packing from an
//! RGBA16F render target (`packRgb9e5`, `renderIntoRgb9e5`) and unpacking into a storage-capable RGBA16F
//! stand-in (`unpackRgb9e5`).

use gpu::{
    texture_usage, BindGroupEntry, BindingResource, BufferCopy, Command, ComputePipelineDesc, ComputePipelineId, Extent3d,
    Origin3d, ProgrammableStage, Resource, TextureAspect, TextureCopy, TextureDesc, TextureDimension, TextureFormat,
    TextureId, TextureViewDesc, ViewDimension,
};

use super::blit::BlitTarget;
use super::{u32_bytes, view2d, LayoutKey, ModuleKey};
use crate::Context;

impl Context {
    /// Whether images of `format` are drawn to through a stand-in that is packed into them (see `formats::packed_render_target`).
    pub(crate) fn format_packed(&self, format: TextureFormat) -> bool {
        let f = self.adapter.features();
        match format {
            TextureFormat::Rgb9e5Ufloat => true,
            TextureFormat::Rg11b10Ufloat => !f.has(gpu::Feature::Rg11b10UfloatRenderable),
            TextureFormat::R8Snorm | TextureFormat::Rg8Snorm | TextureFormat::Rgba8Snorm => !f.has(gpu::Feature::TextureFormatsTier1),
            _ => false,
        }
    }

    fn rgb9e5_pipeline(&mut self, layout_key: LayoutKey, module_key: ModuleKey) -> ComputePipelineId {
        if let Some(&p) = self.passes.compute.get(&layout_key) {
            return p;
        }
        let adapter = self.adapter.clone();
        let module = self.passes.module(adapter.as_ref(), &module_key);
        let (_, layout) = self.passes.layout(adapter.as_ref(), layout_key);
        let p = adapter.create_compute_pipeline(&ComputePipelineDesc {
            label: "Twilight rgb9e5".into(),
            layout,
            compute: ProgrammableStage { module, entry_point: "main".into() },
        });
        self.passes.compute.insert(layout_key, p);
        p
    }

    /// Packs the texels of `[sx, sy, w, h]` of level 0 / layer 0 of the rgba16float texture `src` (rounding as
    /// EXT_texture_shared_exponent's `packRGB9E5`) into a buffer and copies them into `dst` (rgb9e5ufloat) at
    /// `mip_level` / `origin`. `src` needs `TEXTURE_BINDING`, `dst` `COPY_DST`.
    #[allow(clippy::too_many_arguments)]
    pub fn pack_rgb9e5(&mut self, src: TextureId, sx: u32, sy: u32, w: u32, h: u32, dst: TextureId, mip_level: u32, origin: Origin3d) {
        if w == 0 || h == 0 {
            return;
        }
        self.op_begin();
        let pipeline = self.rgb9e5_pipeline(LayoutKey::Rgb9e5Pack, ModuleKey::Rgb9e5Pack);
        let adapter = self.adapter.clone();
        let (bgl, _) = self.passes.layout(adapter.as_ref(), LayoutKey::Rgb9e5Pack);
        let bytes_per_row = (w * 4).next_multiple_of(256);
        let buffer = self.stream.temp_buffer(
            "Twilight rgb9e5 pack",
            u64::from(bytes_per_row) * u64::from(h),
            gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_SRC,
        );
        let view = self.temp_view(src, &view2d(None, 0, 0, TextureAspect::All));
        let ub = self.stage_uniform(&u32_bytes(&[sx, sy, w, h]));
        let group = self.temp_bind_group(
            bgl,
            vec![
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(view) },
                BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer, offset: 0, size: None } },
                BindGroupEntry { binding: 2, resource: ub },
            ],
        );
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pipeline));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        self.stream.pass_command(Command::Dispatch { x: w.div_ceil(8), y: h.div_ceil(8), z: 1 });
        self.stream.command(Command::CopyBufferToTexture {
            src: BufferCopy { buffer, offset: 0, bytes_per_row, rows_per_image: h },
            dst: TextureCopy { texture: dst, mip_level, origin, aspect: TextureAspect::All },
            size: Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        });
        self.op_end();
    }

    /// Copies `[0, 0, w, h]` of level `mip_level`, layer (or 3D slice) `z` of the rgb9e5ufloat texture `src` into
    /// the rgba16float stand-in `dst` (needs `STORAGE_BINDING`; level 0, layer 0) with alpha 1: draws into GL_RGB9_E5
    /// images render into the stand-in. `is_3d`: `src` is a 3D texture.
    #[allow(clippy::too_many_arguments)]
    pub fn unpack_rgb9e5(&mut self, src: TextureId, is_3d: bool, mip_level: u32, z: u32, dst: TextureId, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        self.op_begin();
        let key = LayoutKey::Rgb9e5Unpack { is_3d };
        let pipeline = self.rgb9e5_pipeline(key, ModuleKey::Rgb9e5Unpack { is_3d });
        let adapter = self.adapter.clone();
        let (bgl, _) = self.passes.layout(adapter.as_ref(), key);
        let src_desc = if is_3d {
            TextureViewDesc {
                dimension: Some(ViewDimension::D3),
                base_mip_level: mip_level,
                mip_level_count: Some(1),
                ..TextureViewDesc::default()
            }
        } else {
            TextureViewDesc {
                dimension: Some(ViewDimension::D2Array),
                base_mip_level: mip_level,
                mip_level_count: Some(1),
                base_array_layer: z,
                array_layer_count: Some(1),
                ..TextureViewDesc::default()
            }
        };
        let sv = self.temp_view(src, &src_desc);
        let dv = self.temp_view(dst, &view2d(None, 0, 0, TextureAspect::All));
        let ub = self.stage_uniform(&u32_bytes(&[if is_3d { z } else { 0 }, 0, w, h]));
        let group = self.temp_bind_group(
            bgl,
            vec![
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(sv) },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(dv) },
                BindGroupEntry { binding: 2, resource: ub },
            ],
        );
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pipeline));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        self.stream.pass_command(Command::Dispatch { x: w.div_ceil(8), y: h.div_ceil(8), z: 1 });
        self.stream.end_pass();
        self.op_end();
    }

    /// `glCopyImageSubData` between GL_R11F_G11F_B10F held in rgba16float (on a device that cannot render to the format) and an image of another format
    /// of 32 bits: the bits of the texels are the format's, so they are packed or unpacked through a buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_r11f_stand_in(&mut self, src: TextureCopy, dst: TextureCopy, src_stands_in: bool, w: u32, h: u32) {
        if w == 0 || h == 0 {
            return;
        }
        self.op_begin();
        let adapter = self.adapter.clone();
        let bytes_per_row = (w * 4).next_multiple_of(256);
        let buffer = self.stream.temp_buffer("Twilight r11f copy", u64::from(bytes_per_row) * u64::from(h), gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_SRC | gpu::buffer_usage::COPY_DST);
        let size = Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let temp = adapter.create_texture(&TextureDesc {
            label: "Twilight r11f copy",
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: texture_usage::COPY_SRC | texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING | texture_usage::STORAGE_BINDING,
            view_formats: Vec::new(),
        });
        let at_zero = TextureCopy { texture: temp, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All };
        let key = if src_stands_in { LayoutKey::R11fPack } else { LayoutKey::R11fUnpack };
        let pipeline = self.rgb9e5_pipeline(key, if src_stands_in { ModuleKey::R11fPack } else { ModuleKey::R11fUnpack });
        let (bgl, _) = self.passes.layout(adapter.as_ref(), key);
        let view = self.temp_view(temp, &view2d(None, 0, 0, TextureAspect::All));
        let ub = self.stage_uniform(&u32_bytes(&[0, 0, w, h, bytes_per_row / 4, 0, 0, 0]));
        let texture = BindGroupEntry { binding: if src_stands_in { 0 } else { 1 }, resource: BindingResource::TextureView(view) };
        let words = BindGroupEntry { binding: if src_stands_in { 1 } else { 0 }, resource: BindingResource::Buffer { buffer, offset: 0, size: None } };
        let group = self.temp_bind_group(bgl, vec![texture, words, BindGroupEntry { binding: 2, resource: ub }]);
        let layout = BufferCopy { buffer, offset: 0, bytes_per_row, rows_per_image: h };
        self.stream.end_pass();
        if src_stands_in {
            self.stream.command(Command::CopyTextureToTexture { src, dst: at_zero, size });
        } else {
            self.stream.command(Command::CopyTextureToBuffer { src, dst: layout, size });
        }
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pipeline));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        self.stream.pass_command(Command::Dispatch { x: w.div_ceil(8), y: h.div_ceil(8), z: 1 });
        self.stream.end_pass();
        if src_stands_in {
            self.stream.command(Command::CopyBufferToTexture { src: layout, dst, size });
        } else {
            self.stream.command(Command::CopyTextureToTexture { src: at_zero, dst, size });
        }
        self.stream.release_after_submit(Resource::Texture(temp));
        self.op_end();
    }

    /// Renders into a `w` x `h` region of the rgb9e5ufloat texture `dst`: `draw` renders (blits) into an
    /// rgba16float temporary of that size, whose texels are then packed into `dst` at `mip_level` / `origin`.
    pub fn render_into_rgb9e5(
        &mut self,
        format: TextureFormat,
        dst: TextureId,
        mip_level: u32,
        origin: Origin3d,
        w: u32,
        h: u32,
        draw: impl FnOnce(&mut Context, &BlitTarget),
    ) {
        if w == 0 || h == 0 {
            return;
        }
        self.op_begin();
        let tmp = self.adapter.create_texture(&TextureDesc {
            label: "Twilight rgb9e5 render target",
            size: Extent3d::d2(w, h),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            usage: texture_usage::RENDER_ATTACHMENT | texture_usage::TEXTURE_BINDING,
            view_formats: Vec::new(),
        });
        self.passes.temps.push(Resource::Texture(tmp));
        let view = self.temp_view(tmp, &view2d(None, 0, 0, TextureAspect::All));
        draw(self, &BlitTarget::color(view, TextureFormat::Rgba16Float, w, h));
        self.pack_stand_in(format, tmp, 0, 0, w, h, dst, mip_level, origin);
        self.op_end();
    }

    /// Fills `dst` (`w` x `h` texels, `row_bytes` a row) from `bytes` bytes of 16-bit normalized components at `offset` of `buffer`.
    #[allow(clippy::too_many_arguments)]
    pub fn unpack_norm_buffer(&mut self, held: crate::passes::HeldNorm, buffer: gpu::BufferId, offset: u64, bytes: u64, row_bytes: u64, dst: TextureId, w: u32, h: u32) {
        self.op_begin();
        let adapter = self.adapter.clone();
        let size = bytes.next_multiple_of(4).max(4);
        let words = self.stream.temp_buffer("Twilight normalized buffer texture", size, gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_DST);
        let extent = Extent3d::d2(w, h);
        let t = adapter.create_texture(&TextureDesc {
            label: "Twilight normalized buffer texture",
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: held.format,
            usage: texture_usage::COPY_SRC | texture_usage::STORAGE_BINDING,
            view_formats: Vec::new(),
        });
        self.stream.end_pass();
        self.stream.command(Command::CopyBufferToBuffer { src: buffer, src_offset: offset, dst: words, dst_offset: 0, size });
        let key = LayoutKey::NormUnpack { n: held.n, bits: held.bits, signed: held.signed, format: held.format };
        let pipeline = self.rgb9e5_pipeline(key, ModuleKey::NormUnpack { n: held.n, bits: held.bits, signed: held.signed, format: held.format });
        let (bgl, _) = self.passes.layout(adapter.as_ref(), key);
        let view = self.temp_view(t, &view2d(None, 0, 0, TextureAspect::All));
        let ub = self.stage_uniform(&u32_bytes(&[0, 0, w, h, (row_bytes / 4) as u32, 0, 0, 0]));
        let group = self.temp_bind_group(
            bgl,
            vec![
                BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer: words, offset: 0, size: None } },
                BindGroupEntry { binding: 1, resource: BindingResource::TextureView(view) },
                BindGroupEntry { binding: 2, resource: ub },
            ],
        );
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pipeline));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        self.stream.pass_command(Command::Dispatch { x: w.div_ceil(8), y: h.div_ceil(8), z: 1 });
        self.stream.end_pass();
        let at_zero = |texture: TextureId| TextureCopy { texture, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All };
        self.stream.command(Command::CopyTextureToTexture { src: at_zero(t), dst: at_zero(dst), size: extent });
        self.stream.release_after_submit(Resource::Texture(t));
        self.op_end();
    }

    /// Copies the bits of `units` (texels, or blocks of a compressed format) of `texel_bytes` bytes each between images whose formats have the same size in GL,
    /// where a side holds its 16-bit normalized values in floats.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_through_bits(&mut self, src: TextureCopy, src_size: Extent3d, src_held: Option<crate::passes::HeldNorm>, dst: TextureCopy, dst_size: Extent3d, dst_held: Option<crate::passes::HeldNorm>, texel_bytes: u32, units: (u32, u32)) {
        let (uw, uh) = units;
        if uw == 0 || uh == 0 {
            return;
        }
        self.op_begin();
        let adapter = self.adapter.clone();
        let bytes_per_row = (uw * texel_bytes).next_multiple_of(256);
        let buffer = self.stream.temp_buffer("Twilight copy of normalized bits", u64::from(bytes_per_row) * u64::from(uh), gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_SRC | gpu::buffer_usage::COPY_DST);
        let layout = BufferCopy { buffer, offset: 0, bytes_per_row, rows_per_image: uh };
        let ub = self.stage_uniform(&u32_bytes(&[0, 0, uw, uh, bytes_per_row / 4, 0, 0, 0]));
        let mut temp = |format: TextureFormat, usage: u32| {
            adapter.create_texture(&TextureDesc {
                label: "Twilight copy of normalized bits",
                size: Extent3d { width: uw, height: uh, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format,
                usage,
                view_formats: Vec::new(),
            })
        };
        let at_zero = |texture: TextureId| TextureCopy { texture, mip_level: 0, origin: Origin3d::default(), aspect: TextureAspect::All };
        self.stream.end_pass();
        match src_held {
            None => self.stream.command(Command::CopyTextureToBuffer { src, dst: layout, size: src_size }),
            Some(held) => {
                let t = temp(held.format, texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING);
                self.stream.command(Command::CopyTextureToTexture { src, dst: at_zero(t), size: src_size });
                let key = LayoutKey::NormPack { n: held.n, bits: held.bits, signed: held.signed };
                let pipeline = self.rgb9e5_pipeline(key, ModuleKey::NormPack { n: held.n, bits: held.bits, signed: held.signed });
                let (bgl, _) = self.passes.layout(adapter.as_ref(), key);
                let view = self.temp_view(t, &view2d(None, 0, 0, TextureAspect::All));
                let group = self.temp_bind_group(
                    bgl,
                    vec![
                        BindGroupEntry { binding: 0, resource: BindingResource::TextureView(view) },
                        BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer, offset: 0, size: None } },
                        BindGroupEntry { binding: 2, resource: ub.clone() },
                    ],
                );
                self.stream.begin_compute_pass();
                self.stream.pass_command(Command::SetComputePipeline(pipeline));
                self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
                self.stream.pass_command(Command::Dispatch { x: 1, y: uh, z: 1 });
                self.stream.end_pass();
                self.stream.release_after_submit(Resource::Texture(t));
            }
        }
        match dst_held {
            None => self.stream.command(Command::CopyBufferToTexture { src: layout, dst, size: dst_size }),
            // 8-bit snorm components: the device's own conversion, as every texture of the format sampled gives it (it need not be the correctly
            // rounded one): the bytes into a texture of the snorm format, drawn into the floats.
            Some(held) if held.bits == 8 => {
                let snorm = match held.n {
                    1 => TextureFormat::R8Snorm,
                    2 => TextureFormat::Rg8Snorm,
                    _ => TextureFormat::Rgba8Snorm,
                };
                let bytes_t = temp(snorm, texture_usage::COPY_DST | texture_usage::TEXTURE_BINDING);
                let floats = temp(held.format, texture_usage::COPY_SRC | texture_usage::RENDER_ATTACHMENT);
                let one = Extent3d { width: uw, height: uh, depth_or_array_layers: 1 };
                self.stream.command(Command::CopyBufferToTexture { src: layout, dst: at_zero(bytes_t), size: one });
                let sv = self.temp_view(bytes_t, &view2d(None, 0, 0, TextureAspect::All));
                let dv = self.temp_view(floats, &view2d(None, 0, 0, TextureAspect::All));
                let rect = [0.0, 0.0, uw as f32, uh as f32];
                self.blit(&super::blit::BlitSource::new(sv, super::SampleKind::Float, uw, uh), &super::blit::BlitTarget::color(dv, held.format, uw, uh), rect, rect, false, None);
                self.stream.end_pass();
                self.stream.command(Command::CopyTextureToTexture { src: at_zero(floats), dst, size: dst_size });
                self.stream.release_after_submit(Resource::Texture(bytes_t));
                self.stream.release_after_submit(Resource::Texture(floats));
            }
            Some(held) => {
                let t = temp(held.format, texture_usage::COPY_SRC | texture_usage::STORAGE_BINDING);
                let key = LayoutKey::NormUnpack { n: held.n, bits: held.bits, signed: held.signed, format: held.format };
                let pipeline = self.rgb9e5_pipeline(key, ModuleKey::NormUnpack { n: held.n, bits: held.bits, signed: held.signed, format: held.format });
                let (bgl, _) = self.passes.layout(adapter.as_ref(), key);
                let view = self.temp_view(t, &view2d(None, 0, 0, TextureAspect::All));
                let group = self.temp_bind_group(
                    bgl,
                    vec![
                        BindGroupEntry { binding: 0, resource: BindingResource::Buffer { buffer, offset: 0, size: None } },
                        BindGroupEntry { binding: 1, resource: BindingResource::TextureView(view) },
                        BindGroupEntry { binding: 2, resource: ub },
                    ],
                );
                self.stream.begin_compute_pass();
                self.stream.pass_command(Command::SetComputePipeline(pipeline));
                self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
                self.stream.pass_command(Command::Dispatch { x: uw.div_ceil(8), y: uh.div_ceil(8), z: 1 });
                self.stream.end_pass();
                self.stream.command(Command::CopyTextureToTexture { src: at_zero(t), dst, size: dst_size });
                self.stream.release_after_submit(Resource::Texture(t));
            }
        }
        self.op_end();
    }

    /// Packs the texels of `[sx, sy, w, h]` of the rgba16float stand-in `src` into `dst`, of the format `format` that the device cannot render to.
    #[allow(clippy::too_many_arguments)]
    pub fn pack_stand_in(&mut self, format: TextureFormat, src: TextureId, sx: u32, sy: u32, w: u32, h: u32, dst: TextureId, mip_level: u32, origin: Origin3d) {
        let norm = |n: u32| (LayoutKey::NormPack { n, bits: 8, signed: true }, ModuleKey::NormPack { n, bits: 8, signed: true }, n, true);
        let (layout, module, bytes, per_row) = match format {
            TextureFormat::Rgb9e5Ufloat => return self.pack_rgb9e5(src, sx, sy, w, h, dst, mip_level, origin),
            TextureFormat::Rg11b10Ufloat => (LayoutKey::R11fPack, ModuleKey::R11fPack, 4, false),
            TextureFormat::R8Snorm => norm(1),
            TextureFormat::Rg8Snorm => norm(2),
            _ => norm(4),
        };
        if w == 0 || h == 0 {
            return;
        }
        self.op_begin();
        let pipeline = self.rgb9e5_pipeline(layout, module);
        let adapter = self.adapter.clone();
        let (bgl, _) = self.passes.layout(adapter.as_ref(), layout);
        let bytes_per_row = (w * bytes).next_multiple_of(256);
        let buffer = self.stream.temp_buffer("Twilight stand-in pack", u64::from(bytes_per_row) * u64::from(h), gpu::buffer_usage::STORAGE | gpu::buffer_usage::COPY_SRC);
        let view = self.temp_view(src, &view2d(None, 0, 0, TextureAspect::All));
        let ub = self.stage_uniform(&u32_bytes(&[sx, sy, w, h, bytes_per_row / 4, 0, 0, 0]));
        let group = self.temp_bind_group(
            bgl,
            vec![
                BindGroupEntry { binding: 0, resource: BindingResource::TextureView(view) },
                BindGroupEntry { binding: 1, resource: BindingResource::Buffer { buffer, offset: 0, size: None } },
                BindGroupEntry { binding: 2, resource: ub },
            ],
        );
        self.stream.end_pass();
        self.stream.begin_compute_pass();
        self.stream.pass_command(Command::SetComputePipeline(pipeline));
        self.stream.pass_command(Command::SetBindGroup { index: 0, group, dynamic_offsets: Vec::new() });
        if per_row {
            self.stream.pass_command(Command::Dispatch { x: 1, y: h, z: 1 });
        } else {
            self.stream.pass_command(Command::Dispatch { x: w.div_ceil(8), y: h.div_ceil(8), z: 1 });
        }
        self.stream.end_pass();
        self.stream.command(Command::CopyBufferToTexture {
            src: BufferCopy { buffer, offset: 0, bytes_per_row, rows_per_image: h },
            dst: TextureCopy { texture: dst, mip_level, origin, aspect: TextureAspect::All },
            size: Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        });
        self.op_end();
    }
}
