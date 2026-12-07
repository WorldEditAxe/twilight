//! Render passes and framebuffers. A subpass becomes one WebGPU render pass; the attachments' load and store ops
//! apply at their first and last use across the subpasses.

use std::sync::Arc;

use vk_types::*;

use crate::device::Device;
use crate::formats::{self, FormatInfo};
use crate::handle::np_handle;
use crate::resource::ImageView;
use crate::util::slice;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AttRef {
    /// `VK_ATTACHMENT_UNUSED` for a hole.
    pub attachment: u32,
    pub layout: VkImageLayout,
}

impl AttRef {
    pub const UNUSED: AttRef = AttRef { attachment: VK_ATTACHMENT_UNUSED, layout: VK_IMAGE_LAYOUT_UNDEFINED };

    pub fn used(&self) -> Option<usize> {
        (self.attachment != VK_ATTACHMENT_UNUSED).then_some(self.attachment as usize)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AttachmentDesc {
    pub info: FormatInfo,
    pub samples: u32,
    pub load_op: VkAttachmentLoadOp,
    pub store_op: VkAttachmentStoreOp,
    pub stencil_load_op: VkAttachmentLoadOp,
    pub stencil_store_op: VkAttachmentStoreOp,
    pub initial_layout: VkImageLayout,
    pub final_layout: VkImageLayout,
    /// The attachment is resolved into without the transfer function of an sRGB format (`VK_KHR_maintenance10`): the stored
    /// values are averaged as they are.
    pub skip_transfer: bool,
}

/// What a subpass resolves its multisampled depth/stencil attachment into (`VK_KHR_depth_stencil_resolve`): the single-sampled
/// attachment and the mode of each aspect (`VK_RESOLVE_MODE_NONE` leaves the aspect alone).
#[derive(Clone, Copy, Debug)]
pub struct DepthResolve {
    pub attachment: AttRef,
    pub depth: VkResolveModeFlagBits,
    pub stencil: VkResolveModeFlagBits,
}

/// The shading rate attachment of a subpass (`VK_KHR_fragment_shading_rate`): the attachment, and the size in pixels of a texel.
#[derive(Clone, Copy, Debug)]
pub struct RateAttachment {
    pub attachment: AttRef,
    pub texel: (u32, u32),
}

/// The fragment density map attachment of a render pass (`VK_EXT_fragment_density_map`): the attachment, and the size of the
/// framebuffer the regions of the map are worked out from when it is not the framebuffer's (`vkCmdBeginRendering`: the render
/// area's end).
#[derive(Clone, Copy, Debug)]
pub struct DensityMap {
    pub attachment: AttRef,
    pub extent: Option<(u32, u32)>,
    /// The map is read at the layer a fragment is of (outside a multiview pass, which reads it at the view), not the first
    /// (`VK_VALVE_fragment_density_map_layered`).
    pub per_layer: bool,
}

#[derive(Clone, Debug, Default)]
pub struct SubpassDesc {
    pub inputs: Vec<AttRef>,
    pub colors: Vec<AttRef>,
    pub resolves: Vec<AttRef>,
    /// The mode of each of `resolves` (`VK_RESOLVE_MODE_AVERAGE_BIT` for the ones past the end).
    pub resolve_modes: Vec<VkResolveModeFlagBits>,
    pub depth: Option<AttRef>,
    /// The aspects of the depth/stencil attachment that are not attached (a dynamic rendering with only a depth or only a stencil
    /// attachment, on a format that has both): their tests and writes do nothing, whatever the image holds.
    pub unused_aspects: VkImageAspectFlags,
    pub depth_resolve: Option<DepthResolve>,
    pub preserve: Vec<u32>,
    pub view_mask: u32,
    /// `VkMultisampledRenderToSingleSampledInfoEXT`: the samples the subpass rasterizes with, and renders its single-sampled
    /// attachments with (0: the subpass renders to the attachments' own samples).
    pub single_samples: u32,
    /// How such a subpass resolves its single-sampled attachments into themselves when it ends: the mode of each of `colors`
    /// (`VK_RESOLVE_MODE_NONE`: the one of the format, average or sample zero) and of the depth and the stencil.
    pub single_modes: SingleModes,
    pub rate: Option<RateAttachment>,
    /// The subpass resolves the multisampled attachments of the ones before it with shaders (`VK_EXT_custom_resolve`): its color
    /// and depth/stencil attachments are the single-sampled ones it writes, and its draws are made once for each pixel (the
    /// samples of the multisampled attachments are read through descriptors).
    pub custom_resolve: bool,
}

#[derive(Clone, Debug, Default)]
pub struct SingleModes {
    pub colors: Vec<VkResolveModeFlagBits>,
    pub depth: VkResolveModeFlagBits,
    pub stencil: VkResolveModeFlagBits,
}

pub struct RenderPass {
    pub id: u64,
    pub attachments: Vec<AttachmentDesc>,
    pub subpasses: Vec<SubpassDesc>,
    /// First and last subpass that touches each attachment (references and preserves).
    pub first_use: Vec<u32>,
    pub last_use: Vec<u32>,
    /// The fragment density map every subpass is shaded by.
    pub density: Option<DensityMap>,
}

np_handle!(RenderPass, VkRenderPass);

impl RenderPass {
    pub fn new(dev: &Device, attachments: Vec<AttachmentDesc>, subpasses: Vec<SubpassDesc>) -> Result<Arc<RenderPass>, VkResult> {
        RenderPass::with_density(dev, attachments, subpasses, None)
    }

    pub fn with_density(dev: &Device, attachments: Vec<AttachmentDesc>, subpasses: Vec<SubpassDesc>, density: Option<DensityMap>) -> Result<Arc<RenderPass>, VkResult> {
        if subpasses.is_empty() {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        let n = attachments.len();
        let mut first = vec![u32::MAX; n];
        let mut last = vec![0u32; n];
        for (s, sp) in subpasses.iter().enumerate() {
            let refs = sp.inputs.iter().chain(&sp.colors).chain(&sp.resolves).chain(sp.depth.iter()).chain(sp.depth_resolve.iter().map(|r| &r.attachment)).chain(sp.rate.iter().map(|r| &r.attachment));
            for a in refs.filter_map(AttRef::used) {
                if a >= n {
                    return Err(VK_ERROR_INITIALIZATION_FAILED);
                }
                first[a] = first[a].min(s as u32);
                last[a] = last[a].max(s as u32);
            }
            // (A subpass that only preserves an attachment does not use it: its load operation is the first subpass's that does.)
            for &a in &sp.preserve {
                if a as usize >= n {
                    return Err(VK_ERROR_INITIALIZATION_FAILED);
                }
                last[a as usize] = last[a as usize].max(s as u32);
            }
        }
        // (The density map is read by every subpass.)
        if let Some(a) = density.and_then(|d| d.attachment.used()) {
            if a >= n {
                return Err(VK_ERROR_INITIALIZATION_FAILED);
            }
            first[a] = 0;
            last[a] = subpasses.len() as u32 - 1;
        }
        // An attachment no subpass uses is loaded and stored by the first subpass (Vulkan still applies its ops).
        for a in 0..n {
            if first[a] == u32::MAX {
                first[a] = 0;
            }
        }
        Ok(Arc::new(RenderPass { id: dev.next_id(), attachments, subpasses, first_use: first, last_use: last, density }))
    }

    /// `vkCreateRenderPass`.
    ///
    /// # Safety
    /// `ci` must be a valid create info.
    pub unsafe fn from_create_info(dev: &Device, ci: &VkRenderPassCreateInfo) -> Result<Arc<RenderPass>, VkResult> {
        // SAFETY: counts and pointers come from a valid create info.
        let (atts, subs) = unsafe { (slice(ci.pAttachments, ci.attachmentCount), slice(ci.pSubpasses, ci.subpassCount)) };
        let mut attachments = Vec::new();
        for a in atts {
            attachments.push(AttachmentDesc {
                info: formats::format_info(a.format).ok_or(VK_ERROR_FORMAT_NOT_SUPPORTED)?,
                samples: a.samples as u32,
                load_op: a.loadOp,
                store_op: a.storeOp,
                stencil_load_op: a.stencilLoadOp,
                stencil_store_op: a.stencilStoreOp,
                initial_layout: a.initialLayout,
                final_layout: a.finalLayout,
                skip_transfer: false,
            });
        }
        let aref = |r: &VkAttachmentReference| AttRef { attachment: r.attachment, layout: r.layout };
        let mut subpasses = Vec::new();
        // SAFETY: a valid pNext chain.
        let view_masks: &[u32] = unsafe { crate::util::find::<VkRenderPassMultiviewCreateInfo>(ci.pNext).map_or(&[], |m| slice(m.pViewMasks, m.subpassCount)) };
        for (si, s) in subs.iter().enumerate() {
            if s.pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS {
                return Err(VK_ERROR_FEATURE_NOT_PRESENT);
            }
            // SAFETY: as above.
            let (inputs, colors, resolves, preserve) = unsafe {
                (
                    slice(s.pInputAttachments, s.inputAttachmentCount),
                    slice(s.pColorAttachments, s.colorAttachmentCount),
                    slice(s.pResolveAttachments, if s.pResolveAttachments.is_null() { 0 } else { s.colorAttachmentCount }),
                    slice(s.pPreserveAttachments, s.preserveAttachmentCount),
                )
            };
            subpasses.push(SubpassDesc {
                inputs: inputs.iter().map(aref).collect(),
                colors: colors.iter().map(aref).collect(),
                resolves: resolves.iter().map(aref).collect(),
                resolve_modes: Vec::new(),
                // SAFETY: a non-null depth reference points to one.
                depth: unsafe { s.pDepthStencilAttachment.as_ref() }.map(aref),
                unused_aspects: 0,
                depth_resolve: None,
                preserve: preserve.to_vec(),
                view_mask: view_masks.get(si).copied().unwrap_or(0),
                single_samples: 0,
                single_modes: SingleModes::default(),
                rate: None,
                custom_resolve: s.flags & VK_SUBPASS_DESCRIPTION_CUSTOM_RESOLVE_BIT_EXT != 0,
            });
        }
        // SAFETY: a valid pNext chain.
        let density = unsafe { crate::util::find::<VkRenderPassFragmentDensityMapCreateInfoEXT>(ci.pNext) }
            .map(|d| DensityMap {
                attachment: AttRef { attachment: d.fragmentDensityMapAttachment.attachment, layout: d.fragmentDensityMapAttachment.layout },
                extent: None,
                per_layer: ci.flags & VK_RENDER_PASS_CREATE_PER_LAYER_FRAGMENT_DENSITY_BIT_VALVE != 0,
            });
        RenderPass::with_density(dev, attachments, subpasses, density)
    }

    /// `vkCreateRenderPass2`.
    ///
    /// # Safety
    /// `ci` must be a valid create info.
    pub unsafe fn from_create_info2(dev: &Device, ci: &VkRenderPassCreateInfo2) -> Result<Arc<RenderPass>, VkResult> {
        // SAFETY: counts and pointers come from a valid create info.
        let (atts, subs) = unsafe { (slice(ci.pAttachments, ci.attachmentCount), slice(ci.pSubpasses, ci.subpassCount)) };
        let mut attachments = Vec::new();
        for a in atts {
            attachments.push(AttachmentDesc {
                info: formats::format_info(a.format).ok_or(VK_ERROR_FORMAT_NOT_SUPPORTED)?,
                samples: a.samples as u32,
                load_op: a.loadOp,
                store_op: a.storeOp,
                stencil_load_op: a.stencilLoadOp,
                stencil_store_op: a.stencilStoreOp,
                initial_layout: a.initialLayout,
                final_layout: a.finalLayout,
                skip_transfer: a.flags & VK_ATTACHMENT_DESCRIPTION_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR != 0,
            });
        }
        let aref = |r: &VkAttachmentReference2| AttRef { attachment: r.attachment, layout: r.layout };
        let mut subpasses = Vec::new();
        for s in subs {
            if s.pipelineBindPoint != VK_PIPELINE_BIND_POINT_GRAPHICS {
                return Err(VK_ERROR_FEATURE_NOT_PRESENT);
            }
            // SAFETY: as above.
            let (inputs, colors, resolves, preserve) = unsafe {
                (
                    slice(s.pInputAttachments, s.inputAttachmentCount),
                    slice(s.pColorAttachments, s.colorAttachmentCount),
                    slice(s.pResolveAttachments, if s.pResolveAttachments.is_null() { 0 } else { s.colorAttachmentCount }),
                    slice(s.pPreserveAttachments, s.preserveAttachmentCount),
                )
            };
            // SAFETY: a valid pNext chain.
            let (single, ds_resolve, rate) = unsafe {
                (
                    crate::util::find::<VkMultisampledRenderToSingleSampledInfoEXT>(s.pNext).filter(|m| m.multisampledRenderToSingleSampledEnable != 0),
                    crate::util::find::<VkSubpassDescriptionDepthStencilResolve>(s.pNext),
                    crate::util::find::<VkFragmentShadingRateAttachmentInfoKHR>(s.pNext),
                )
            };
            subpasses.push(SubpassDesc {
                inputs: inputs.iter().map(aref).collect(),
                colors: colors.iter().map(aref).collect(),
                resolves: resolves.iter().map(aref).collect(),
                resolve_modes: Vec::new(),
                // SAFETY: a non-null depth reference points to one.
                depth: unsafe { s.pDepthStencilAttachment.as_ref() }.map(aref),
                unused_aspects: 0,
                // (The modes of a depth/stencil attachment that resolves into itself are the ones of a resolve without an attachment.)
                single_samples: single.map_or(0, |m| m.rasterizationSamples as u32),
                single_modes: SingleModes { colors: Vec::new(), depth: ds_resolve.map_or(0, |r| r.depthResolveMode), stencil: ds_resolve.map_or(0, |r| r.stencilResolveMode) },
                depth_resolve: ds_resolve.and_then(|r| {
                    // SAFETY: a non-null reference points to one.
                    let attachment = unsafe { r.pDepthStencilResolveAttachment.as_ref() }.map(aref)?;
                    let (depth, stencil) = (r.depthResolveMode, r.stencilResolveMode);
                    (attachment.used().is_some() && (depth != VK_RESOLVE_MODE_NONE || stencil != VK_RESOLVE_MODE_NONE))
                        .then_some(DepthResolve { attachment, depth, stencil })
                }),
                preserve: preserve.to_vec(),
                view_mask: s.viewMask,
                rate: rate.and_then(|r| {
                    // SAFETY: a non-null reference points to one.
                    let attachment = unsafe { r.pFragmentShadingRateAttachment.as_ref() }.map(aref)?;
                    attachment.used().map(|_| RateAttachment { attachment, texel: (r.shadingRateAttachmentTexelSize.width, r.shadingRateAttachmentTexelSize.height) })
                }),
                custom_resolve: s.flags & VK_SUBPASS_DESCRIPTION_CUSTOM_RESOLVE_BIT_EXT != 0,
            });
        }
        // SAFETY: a valid pNext chain.
        let density = unsafe { crate::util::find::<VkRenderPassFragmentDensityMapCreateInfoEXT>(ci.pNext) }
            .map(|d| DensityMap {
                attachment: AttRef { attachment: d.fragmentDensityMapAttachment.attachment, layout: d.fragmentDensityMapAttachment.layout },
                extent: None,
                per_layer: ci.flags & VK_RENDER_PASS_CREATE_PER_LAYER_FRAGMENT_DENSITY_BIT_VALVE != 0,
            });
        RenderPass::with_density(dev, attachments, subpasses, density)
    }

    /// Color target formats of subpass `s` (`None` for holes).
    pub fn color_formats(&self, s: usize) -> Vec<Option<FormatInfo>> {
        self.subpasses[s].colors.iter().map(|r| r.used().map(|a| self.attachments[a].info)).collect()
    }

    /// Whether subpass `s` renders into an attachment (a draw asks this: it needs no formats, which are large to copy).
    pub fn renders_to_attachments(&self, s: usize) -> bool {
        let sp = &self.subpasses[s];
        sp.colors.iter().any(|r| r.used().is_some()) || sp.depth.and_then(|r| r.used()).is_some()
    }

    pub fn depth_format(&self, s: usize) -> Option<FormatInfo> {
        self.subpasses[s].depth.and_then(|r| r.used()).map(|a| self.attachments[a].info)
    }

    /// The targets of subpass `s` rendered with `samples` samples.
    pub fn targets(&self, s: usize, samples: u32) -> crate::pipeline::Targets {
        crate::pipeline::Targets::new(self.color_formats(s), self.depth_format(s), samples).with_unused_aspects(self.subpasses[s].unused_aspects)
    }

    /// Sample count of subpass `s` (that of its first used attachment).
    pub fn samples(&self, s: usize) -> u32 {
        let sp = &self.subpasses[s];
        if sp.single_samples > 1 {
            return sp.single_samples;
        }
        sp.colors.iter().chain(sp.depth.iter()).find_map(AttRef::used).map_or(1, |a| self.attachments[a].samples)
    }
}

/// What `vkCmdBeginRendering` begins: a render pass of one subpass and an imageless framebuffer made from the
/// attachments, so that dynamic rendering runs through the same machinery as a render pass.
pub struct Rendering {
    pub rp: Arc<RenderPass>,
    pub fb: Arc<Framebuffer>,
    /// The views of the pass's attachments, by attachment index.
    pub views: Vec<Arc<ImageView>>,
    /// The clear values, by attachment index.
    pub clears: Vec<VkClearValue>,
}

impl Rendering {
    /// # Safety
    /// `info` must be a valid rendering info whose image views are live handles.
    pub unsafe fn new(dev: &Device, info: &VkRenderingInfo) -> Result<Rendering, VkResult> {
        let resuming = info.flags & VK_RENDERING_RESUMING_BIT != 0;
        let suspending = info.flags & VK_RENDERING_SUSPENDING_BIT != 0;
        let mut attachments: Vec<AttachmentDesc> = Vec::new();
        let mut views: Vec<Arc<ImageView>> = Vec::new();
        let mut clears: Vec<VkClearValue> = Vec::new();
        // A resumed pass continues the suspended one, and a suspended pass is continued: neither may discard.
        let load = |op: VkAttachmentLoadOp| if resuming { VK_ATTACHMENT_LOAD_OP_LOAD } else { op };
        let store = |op: VkAttachmentStoreOp| if suspending { VK_ATTACHMENT_STORE_OP_STORE } else { op };
        let mut desc = |view: &Arc<ImageView>, samples: u32, a: &VkRenderingAttachmentInfo, load_op, store_op, skip_transfer: bool| {
            attachments.push(AttachmentDesc {
                info: view.info,
                samples,
                load_op,
                store_op,
                stencil_load_op: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                stencil_store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
                initial_layout: a.imageLayout,
                final_layout: a.imageLayout,
                skip_transfer,
            });
            attachments.len() - 1
        };

        // SAFETY: valid counts and pointers.
        let color_infos = unsafe { slice(info.pColorAttachments, info.colorAttachmentCount) };
        let mut colors = Vec::new();
        let mut resolves = Vec::new();
        let mut resolve_modes = Vec::new();
        // The mode in which each color attachment that has no resolve attachment resolves into itself, when the pass renders
        // its single-sampled attachments with several samples (`VkMultisampledRenderToSingleSampledInfoEXT`).
        let mut single_colors = Vec::new();
        // The custom resolve (`VK_EXT_custom_resolve`) is a subpass of its own after the rendering's: it writes the resolve
        // attachments of the color and depth/stencil attachments whose resolve mode is the custom one (which resolve nothing
        // by themselves), as single-sampled attachments that are loaded, since only the pixels it draws are written.
        let custom = info.flags & VK_RENDERING_CUSTOM_RESOLVE_BIT_EXT != 0;
        let custom_resolve = |a: &VkRenderingAttachmentInfo| custom && a.resolveMode == VK_RESOLVE_MODE_CUSTOM_BIT_EXT && !a.resolveImageView.is_null();
        let resolve_mode = |a: &VkRenderingAttachmentInfo| if a.resolveMode == VK_RESOLVE_MODE_CUSTOM_BIT_EXT { VK_RESOLVE_MODE_NONE } else { a.resolveMode };
        let mut custom_colors = Vec::new();
        for a in color_infos {
            if a.imageView.is_null() {
                colors.push(AttRef::UNUSED);
                resolves.push(AttRef::UNUSED);
                resolve_modes.push(VK_RESOLVE_MODE_AVERAGE_BIT);
                single_colors.push(VK_RESOLVE_MODE_NONE);
                custom_colors.push(AttRef::UNUSED);
                continue;
            }
            single_colors.push(if a.resolveImageView.is_null() { resolve_mode(a) } else { VK_RESOLVE_MODE_NONE });
            // SAFETY: a live view handle.
            let view = unsafe { ImageView::arc_from_vk(a.imageView) };
            let idx = desc(&view, view.image.samples, a, load(a.loadOp), store(a.storeOp), false);
            views.push(view);
            clears.push(a.clearValue);
            colors.push(AttRef { attachment: idx as u32, layout: a.imageLayout });
            custom_colors.push(if custom_resolve(a) {
                // SAFETY: a live view handle.
                let rv = unsafe { ImageView::arc_from_vk(a.resolveImageView) };
                let mut ra = *a;
                ra.imageLayout = a.resolveImageLayout;
                let ridx = desc(&rv, 1, &ra, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, false);
                views.push(rv);
                clears.push(a.clearValue);
                AttRef { attachment: ridx as u32, layout: a.resolveImageLayout }
            } else {
                AttRef::UNUSED
            });
            if a.resolveMode != VK_RESOLVE_MODE_NONE && a.resolveMode != VK_RESOLVE_MODE_CUSTOM_BIT_EXT && !a.resolveImageView.is_null() {
                // SAFETY: a live view handle.
                let rv = unsafe { ImageView::arc_from_vk(a.resolveImageView) };
                let mut ra = *a;
                ra.imageLayout = a.resolveImageLayout;
                // SAFETY: a valid pNext chain.
                let flags = unsafe { crate::util::find::<VkRenderingAttachmentFlagsInfoKHR>(a.pNext) }.map_or(0, |f| f.flags);
                let skip = flags & VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR != 0;
                let ridx = desc(&rv, 1, &ra, VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE, skip);
                views.push(rv);
                clears.push(a.clearValue);
                resolves.push(AttRef { attachment: ridx as u32, layout: a.resolveImageLayout });
                resolve_modes.push(a.resolveMode);
            } else {
                resolves.push(AttRef::UNUSED);
                resolve_modes.push(VK_RESOLVE_MODE_AVERAGE_BIT);
            }
        }
        if resolves.iter().all(|r| r.used().is_none()) {
            resolves.clear();
            resolve_modes.clear();
        }

        // SAFETY: optional valid attachment infos.
        let (depth, stencil) = unsafe { (info.pDepthAttachment.as_ref(), info.pStencilAttachment.as_ref()) };
        let depth = depth.filter(|a| !a.imageView.is_null());
        let stencil = stencil.filter(|a| !a.imageView.is_null());
        let mut depth_ref = None;
        if let Some(main) = depth.or(stencil) {
            // SAFETY: a live view handle.
            let view = unsafe { ImageView::arc_from_vk(main.imageView) };
            let idx = desc(&view, view.image.samples, main, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, false);
            // An aspect that is not attached keeps its contents.
            let a = &mut attachments[idx];
            if let Some(d) = depth {
                a.load_op = load(d.loadOp);
                a.store_op = store(d.storeOp);
            }
            if let Some(s) = stencil {
                a.stencil_load_op = load(s.loadOp);
                a.stencil_store_op = store(s.storeOp);
            } else {
                a.stencil_load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
                a.stencil_store_op = VK_ATTACHMENT_STORE_OP_STORE;
            }
            // The clear values of both aspects share the attachment's.
            let mut cv = main.clearValue;
            // SAFETY: a depth/stencil clear value.
            unsafe {
                if let Some(d) = depth {
                    cv.depthStencil.depth = d.clearValue.depthStencil.depth;
                }
                if let Some(s) = stencil {
                    cv.depthStencil.stencil = s.clearValue.depthStencil.stencil;
                }
            }
            views.push(view);
            clears.push(cv);
            depth_ref = Some(AttRef { attachment: idx as u32, layout: main.imageLayout });
        }
        // The aspects that resolve, into the one view (the attachments of both aspects share a view, and so do their resolves).
        let mut depth_resolve = None;
        fn resolving(a: Option<&VkRenderingAttachmentInfo>) -> Option<&VkRenderingAttachmentInfo> {
            a.filter(|a| a.resolveMode != VK_RESOLVE_MODE_NONE && a.resolveMode != VK_RESOLVE_MODE_CUSTOM_BIT_EXT && !a.resolveImageView.is_null())
        }
        let (rd, rs) = (resolving(depth), resolving(stencil));
        if let (Some(main), Some(_)) = (rd.or(rs), depth_ref) {
            // SAFETY: a live view handle.
            let rv = unsafe { ImageView::arc_from_vk(main.resolveImageView) };
            // (The aspect that does not resolve keeps its contents: the resolve target is loaded and stored.)
            attachments.push(AttachmentDesc {
                info: rv.info,
                samples: 1,
                load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                stencil_load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                stencil_store_op: VK_ATTACHMENT_STORE_OP_STORE,
                initial_layout: main.resolveImageLayout,
                final_layout: main.resolveImageLayout,
                skip_transfer: false,
            });
            let ridx = attachments.len() - 1;
            views.push(rv);
            clears.push(main.clearValue);
            depth_resolve = Some(DepthResolve {
                attachment: AttRef { attachment: ridx as u32, layout: main.resolveImageLayout },
                depth: rd.map_or(VK_RESOLVE_MODE_NONE, |a| a.resolveMode),
                stencil: rs.map_or(VK_RESOLVE_MODE_NONE, |a| a.resolveMode),
            });
        }

        // The custom resolve writes the one view of both aspects, loaded and stored whole.
        let mut custom_depth = None;
        if let Some(main) = depth.filter(|a| custom_resolve(a)).or(stencil.filter(|a| custom_resolve(a))) {
            // SAFETY: a live view handle.
            let rv = unsafe { ImageView::arc_from_vk(main.resolveImageView) };
            attachments.push(AttachmentDesc {
                info: rv.info,
                samples: 1,
                load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                stencil_load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                stencil_store_op: VK_ATTACHMENT_STORE_OP_STORE,
                initial_layout: main.resolveImageLayout,
                final_layout: main.resolveImageLayout,
                skip_transfer: false,
            });
            views.push(rv);
            clears.push(main.clearValue);
            custom_depth = Some(AttRef { attachment: attachments.len() as u32 - 1, layout: main.resolveImageLayout });
        }

        // The shading rate attachment is an attachment of the pass the subpass only names (it is not drawn to, and not sized with).
        // SAFETY: a valid pNext chain, and a live view handle.
        let rate = unsafe { crate::util::find::<VkRenderingFragmentShadingRateAttachmentInfoKHR>(info.pNext) }.filter(|r| !r.imageView.is_null()).map(|r| {
            let view = unsafe { ImageView::arc_from_vk(r.imageView) };
            attachments.push(AttachmentDesc {
                info: view.info,
                samples: 1,
                load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                store_op: VK_ATTACHMENT_STORE_OP_STORE,
                stencil_load_op: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                stencil_store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
                initial_layout: r.imageLayout,
                final_layout: r.imageLayout,
                skip_transfer: false,
            });
            views.push(view);
            clears.push(crate::exec::zero_clear());
            RateAttachment { attachment: AttRef { attachment: attachments.len() as u32 - 1, layout: r.imageLayout }, texel: (r.shadingRateAttachmentTexelSize.width, r.shadingRateAttachmentTexelSize.height) }
        });
        // The fragment density map is one the same way, and the regions of it are those of the render area's end.
        // SAFETY: a valid pNext chain, and a live view handle.
        let density = unsafe { crate::util::find::<VkRenderingFragmentDensityMapAttachmentInfoEXT>(info.pNext) }.filter(|d| !d.imageView.is_null()).map(|d| {
            let view = unsafe { ImageView::arc_from_vk(d.imageView) };
            attachments.push(AttachmentDesc {
                info: view.info,
                samples: 1,
                load_op: VK_ATTACHMENT_LOAD_OP_LOAD,
                store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
                stencil_load_op: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                stencil_store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
                initial_layout: d.imageLayout,
                final_layout: d.imageLayout,
                skip_transfer: false,
            });
            views.push(view);
            clears.push(crate::exec::zero_clear());
            let area = &info.renderArea;
            DensityMap {
                attachment: AttRef { attachment: attachments.len() as u32 - 1, layout: d.imageLayout },
                extent: Some((area.offset.x.max(0) as u32 + area.extent.width, area.offset.y.max(0) as u32 + area.extent.height)),
                per_layer: info.flags & VK_RENDERING_PER_LAYER_FRAGMENT_DENSITY_BIT_VALVE != 0,
            }
        });
        // SAFETY: a valid pNext chain.
        let single = unsafe { crate::util::find::<VkMultisampledRenderToSingleSampledInfoEXT>(info.pNext) }.filter(|m| m.multisampledRenderToSingleSampledEnable != 0);
        let unattached = |a: Option<&VkRenderingAttachmentInfo>, aspect| if depth_ref.is_some() && a.is_none() { aspect } else { 0 };
        let in_place = |a: Option<&VkRenderingAttachmentInfo>| a.filter(|a| a.resolveImageView.is_null()).map_or(VK_RESOLVE_MODE_NONE, resolve_mode);
        let subpass = SubpassDesc {
            inputs: Vec::new(),
            colors,
            resolves,
            resolve_modes,
            depth: depth_ref,
            unused_aspects: unattached(depth, VK_IMAGE_ASPECT_DEPTH_BIT) | unattached(stencil, VK_IMAGE_ASPECT_STENCIL_BIT),
            depth_resolve,
            preserve: Vec::new(),
            view_mask: info.viewMask,
            single_samples: single.map_or(0, |m| m.rasterizationSamples as u32),
            single_modes: SingleModes { colors: single_colors, depth: in_place(depth), stencil: in_place(stencil) },
            rate,
            custom_resolve: false,
        };
        // (The attachments the custom resolve reads are its inputs, which keeps their contents until it is done with them.)
        let mut subpasses = vec![subpass.clone()];
        if custom {
            let inputs = subpass.colors.iter().copied().chain(subpass.depth).filter(|r| r.used().is_some()).collect();
            subpasses.push(SubpassDesc { inputs, colors: custom_colors, depth: custom_depth, view_mask: info.viewMask, custom_resolve: true, ..Default::default() });
        }
        let rate_index = rate.map(|r| r.attachment.attachment as usize);
        let density_index = density.map(|d| d.attachment.attachment as usize);
        let rp = RenderPass::with_density(dev, attachments, subpasses, density)?;
        let (mut w, mut h) = (u32::MAX, u32::MAX);
        for (i, v) in views.iter().enumerate().filter(|(i, _)| Some(*i) != rate_index && Some(*i) != density_index) {
            let _ = i;
            w = w.min((v.image.extent.width >> v.base_mip).max(1));
            h = h.min((v.image.extent.height >> v.base_mip).max(1));
        }
        let a = &info.renderArea;
        if views.is_empty() {
            w = a.offset.x.max(0) as u32 + a.extent.width;
            h = a.offset.y.max(0) as u32 + a.extent.height;
        }
        let fb = Arc::new(Framebuffer { width: w, height: h, layers: info.layerCount, views: Vec::new(), imageless: true });
        Ok(Rendering { rp, fb, views, clears })
    }
}

pub struct Framebuffer {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub views: Vec<Arc<ImageView>>,
    pub imageless: bool,
}

np_handle!(Framebuffer, VkFramebuffer);

impl Framebuffer {
    /// # Safety
    /// `ci` must be a valid create info whose views are live handles.
    pub unsafe fn from_create_info(ci: &VkFramebufferCreateInfo) -> Arc<Framebuffer> {
        let imageless = ci.flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT != 0;
        let views = if imageless {
            Vec::new()
        } else {
            // SAFETY: valid view handles.
            unsafe { slice(ci.pAttachments, ci.attachmentCount) }.iter().map(|&v| unsafe { ImageView::arc_from_vk(v) }).collect()
        };
        Arc::new(Framebuffer { width: ci.width, height: ci.height, layers: ci.layers, views, imageless })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::test_device;

    fn att(format: VkFormat) -> AttachmentDesc {
        AttachmentDesc {
            info: formats::format_info(format).unwrap(),
            samples: 1,
            load_op: VK_ATTACHMENT_LOAD_OP_CLEAR,
            store_op: VK_ATTACHMENT_STORE_OP_STORE,
            stencil_load_op: VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            stencil_store_op: VK_ATTACHMENT_STORE_OP_DONT_CARE,
            initial_layout: VK_IMAGE_LAYOUT_UNDEFINED,
            final_layout: VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            skip_transfer: false,
        }
    }

    fn r(a: u32) -> AttRef {
        AttRef { attachment: a, layout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL }
    }

    #[test]
    fn first_and_last_use_span_subpasses() {
        let dev = test_device();
        let atts = vec![att(VK_FORMAT_R8G8B8A8_UNORM), att(VK_FORMAT_R16G16B16A16_SFLOAT), att(VK_FORMAT_D32_SFLOAT)];
        let s0 = SubpassDesc { colors: vec![r(1)], depth: Some(r(2)), preserve: vec![0], ..Default::default() };
        let s1 = SubpassDesc { colors: vec![r(0)], inputs: vec![r(1)], depth: Some(r(2)), ..Default::default() };
        let rp = RenderPass::new(&dev, atts, vec![s0, s1]).unwrap();
        // (Attachment 0 is preserved by the first subpass: the second is the first to use it.)
        assert_eq!(rp.first_use, vec![1, 0, 0]);
        assert_eq!(rp.last_use, vec![1, 1, 1]);
        assert_eq!(rp.color_formats(1)[0].unwrap().vk, VK_FORMAT_R8G8B8A8_UNORM);
        assert_eq!(rp.depth_format(0).unwrap().vk, VK_FORMAT_D32_SFLOAT);
    }

    #[test]
    fn a_density_map_is_read_by_every_subpass() {
        let dev = test_device();
        let atts = vec![att(VK_FORMAT_R8G8B8A8_UNORM), att(VK_FORMAT_R8G8_UNORM)];
        let s0 = SubpassDesc { colors: vec![r(0)], ..Default::default() };
        let s1 = SubpassDesc { colors: vec![r(0)], ..Default::default() };
        let map = DensityMap { attachment: AttRef { attachment: 1, layout: VK_IMAGE_LAYOUT_FRAGMENT_DENSITY_MAP_OPTIMAL_EXT }, extent: None, per_layer: false };
        let rp = RenderPass::with_density(&dev, atts.clone(), vec![s0.clone(), s1.clone()], Some(map)).unwrap();
        assert_eq!((rp.first_use[1], rp.last_use[1]), (0, 1));
        assert_eq!(rp.density.unwrap().attachment.used(), Some(1));
        assert!(RenderPass::new(&dev, atts.clone(), vec![s0.clone()]).unwrap().density.is_none());
        // (An attachment that is not there.)
        let bad = DensityMap { attachment: AttRef { attachment: 5, layout: VK_IMAGE_LAYOUT_FRAGMENT_DENSITY_MAP_OPTIMAL_EXT }, extent: None, per_layer: false };
        assert!(RenderPass::with_density(&dev, atts, vec![s0], Some(bad)).is_err());
    }

    fn rendering_image(dev: &Arc<Device>, format: VkFormat, samples: VkSampleCountFlagBits) -> Arc<ImageView> {
        let mut ci: VkImageCreateInfo = unsafe { core::mem::zeroed() };
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = VkExtent3D { width: 16, height: 16, depth: 1 };
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = samples;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        let depth = format == VK_FORMAT_D24_UNORM_S8_UINT;
        ci.usage = if depth { VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT } else { VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT };
        let image = crate::resource::Image::new(dev, &ci).unwrap();
        let mut vi: VkImageViewCreateInfo = unsafe { core::mem::zeroed() };
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        let aspect_mask = if depth { VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT } else { VK_IMAGE_ASPECT_COLOR_BIT };
        vi.subresourceRange = VkImageSubresourceRange { aspectMask: aspect_mask, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
        ImageView::new(&image, &vi).unwrap()
    }

    #[test]
    fn a_rendering_names_the_aspects_of_its_depth_stencil_image_it_does_not_attach() {
        let dev = test_device();
        let view = rendering_image(&dev, VK_FORMAT_D24_UNORM_S8_UINT, VK_SAMPLE_COUNT_1_BIT);
        let mut attachment: VkRenderingAttachmentInfo = unsafe { core::mem::zeroed() };
        attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        attachment.imageView = view.into_vk();
        attachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        let mut info: VkRenderingInfo = unsafe { core::mem::zeroed() };
        info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        info.renderArea = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 16, height: 16 } };
        info.layerCount = 1;
        let unused = |depth: *const VkRenderingAttachmentInfo, stencil: *const VkRenderingAttachmentInfo| {
            let mut info = info;
            (info.pDepthAttachment, info.pStencilAttachment) = (depth, stencil);
            let r = unsafe { Rendering::new(&dev, &info) }.unwrap();
            // (The targets of the subpass say the same.)
            assert_eq!(r.rp.targets(0, 1).unused_aspects, r.rp.subpasses[0].unused_aspects);
            r.rp.subpasses[0].unused_aspects
        };
        assert_eq!(unused(&attachment, core::ptr::null()), VK_IMAGE_ASPECT_STENCIL_BIT);
        assert_eq!(unused(core::ptr::null(), &attachment), VK_IMAGE_ASPECT_DEPTH_BIT);
        assert_eq!(unused(&attachment, &attachment), 0);
        // Nothing is attached: nothing to name.
        assert_eq!(unused(core::ptr::null(), core::ptr::null()), 0);
    }

    #[test]
    fn a_rendering_with_a_custom_resolve_is_the_pass_and_a_subpass_that_writes_the_resolve_attachments() {
        let dev = test_device();
        let (ms, one) = (rendering_image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_4_BIT), rendering_image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT));
        let mut attachment: VkRenderingAttachmentInfo = unsafe { core::mem::zeroed() };
        attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        attachment.imageView = ms.clone().into_vk();
        attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        attachment.resolveMode = VK_RESOLVE_MODE_CUSTOM_BIT_EXT;
        attachment.resolveImageView = one.clone().into_vk();
        attachment.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        let mut info: VkRenderingInfo = unsafe { core::mem::zeroed() };
        info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        info.flags = VK_RENDERING_CUSTOM_RESOLVE_BIT_EXT | VK_RENDERING_FRAGMENT_REGION_BIT_EXT;
        info.renderArea = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 16, height: 16 } };
        info.layerCount = 1;
        info.colorAttachmentCount = 1;
        info.pColorAttachments = &attachment;
        let r = unsafe { Rendering::new(&dev, &info) }.unwrap();
        // The multisampled attachment is drawn in the first subpass and read in the second, which writes the resolve attachment.
        assert_eq!(r.rp.subpasses.len(), 2);
        let (draw, resolve) = (&r.rp.subpasses[0], &r.rp.subpasses[1]);
        assert!(!draw.custom_resolve && draw.resolves.is_empty(), "nothing resolves by itself");
        assert!(resolve.custom_resolve);
        assert_eq!((draw.colors[0].used(), resolve.inputs[0].used(), resolve.colors[0].used()), (Some(0), Some(0), Some(1)));
        assert_eq!((r.rp.samples(0), r.rp.samples(1)), (4, 1));
        // The multisampled attachment is kept until the custom resolve is done with it, the resolve attachment is loaded and stored.
        assert_eq!((r.rp.first_use[0], r.rp.last_use[0]), (0, 1));
        assert_eq!((r.rp.first_use[1], r.rp.last_use[1]), (1, 1));
        assert_eq!((r.rp.attachments[1].load_op, r.rp.attachments[1].store_op), (VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE));
        assert_eq!(r.views.len(), 2);
        // Without the bit it is a pass of one subpass, and a fixed-function resolve resolves.
        info.flags = 0;
        let mut average = attachment;
        average.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
        info.pColorAttachments = &average;
        let r = unsafe { Rendering::new(&dev, &info) }.unwrap();
        assert_eq!(r.rp.subpasses.len(), 1);
        assert_eq!(r.rp.subpasses[0].resolves[0].used(), Some(1));
    }

    #[test]
    fn a_rendering_reads_its_density_map_by_layer_when_it_says_so() {
        let dev = test_device();
        let (color, map) = (rendering_image(&dev, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT), rendering_image(&dev, VK_FORMAT_R8G8_UNORM, VK_SAMPLE_COUNT_1_BIT));
        let mut attachment: VkRenderingAttachmentInfo = unsafe { core::mem::zeroed() };
        attachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        attachment.imageView = color.into_vk();
        attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        let mut density: VkRenderingFragmentDensityMapAttachmentInfoEXT = unsafe { core::mem::zeroed() };
        density.sType = VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_INFO_EXT;
        density.imageView = map.into_vk();
        density.imageLayout = VK_IMAGE_LAYOUT_FRAGMENT_DENSITY_MAP_OPTIMAL_EXT;
        let mut info: VkRenderingInfo = unsafe { core::mem::zeroed() };
        info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        info.pNext = &density as *const _ as *const core::ffi::c_void;
        info.renderArea = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width: 16, height: 16 } };
        info.layerCount = 1;
        info.colorAttachmentCount = 1;
        info.pColorAttachments = &attachment;
        let r = unsafe { Rendering::new(&dev, &info) }.unwrap();
        assert!(!r.rp.density.unwrap().per_layer);
        info.flags = VK_RENDERING_PER_LAYER_FRAGMENT_DENSITY_BIT_VALVE;
        let r = unsafe { Rendering::new(&dev, &info) }.unwrap();
        assert!(r.rp.density.unwrap().per_layer);
    }

    #[test]
    fn a_later_only_attachment_starts_late() {
        let dev = test_device();
        let atts = vec![att(VK_FORMAT_R8G8B8A8_UNORM), att(VK_FORMAT_R8G8B8A8_UNORM)];
        let s0 = SubpassDesc { colors: vec![r(0)], ..Default::default() };
        let s1 = SubpassDesc { colors: vec![r(1)], inputs: vec![r(0)], ..Default::default() };
        let rp = RenderPass::new(&dev, atts, vec![s0, s1]).unwrap();
        assert_eq!((rp.first_use[1], rp.last_use[1]), (1, 1));
        assert_eq!((rp.first_use[0], rp.last_use[0]), (0, 1));
    }

    #[test]
    fn holes_and_bad_references() {
        let dev = test_device();
        let atts = vec![att(VK_FORMAT_R8G8B8A8_UNORM)];
        let s0 = SubpassDesc { colors: vec![AttRef::UNUSED, r(0)], ..Default::default() };
        let rp = RenderPass::new(&dev, atts.clone(), vec![s0]).unwrap();
        let f = rp.color_formats(0);
        assert!(f[0].is_none() && f[1].is_some());
        let bad = SubpassDesc { colors: vec![r(3)], ..Default::default() };
        assert!(RenderPass::new(&dev, atts, vec![bad]).is_err());
        assert!(RenderPass::new(&dev, vec![], vec![]).is_err());
    }
}
