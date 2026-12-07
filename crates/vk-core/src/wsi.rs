//! Window system integration: surfaces and swapchains.
//!
//! A swapchain is a ring of presentable images (images of their own, whose WebGPU textures the swapchain owns).
//! Presenting copies the image into a readback through [`gpu::GraphicsAdapter::present`] and hands the pixels to the
//! registered [`Presenter`], which the platform layer implements (draw to a canvas, `XPutImage`, a Wayland shm buffer
//! ...). Without a presenter the frame is kept in [`Swapchain::last_frame`] only.
//!
//! The readback is complete when `vkQueuePresentKHR` returns, so an image is free for the next acquire at once (a
//! swapchain of a shared present mode has one image, which stays acquired) and a present fence, a present id or a
//! present time is signaled by the time the present call has returned. What the application asked of the presentation
//! engine and the emulator has no display to do (the pre-transform, the composite alpha, the scaling and gravity, the
//! color space, the changed rectangles) is not applied to the pixels: it goes to the presenter with them, in
//! [`FrameInfo`], and the presenter that has a window applies it.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use gpu::{FutureId, Presented, Resource, SurfaceDesc, SurfaceId, TextureId, WaitResult};
use vk_types::*;

use crate::clock::Instant;
use crate::device::Device;
use crate::exec::Exec;
use crate::formats::{self, FormatInfo};
use crate::handle::np_handle;
use crate::latency::Latency;
use crate::present_timing::{self, Timing};
use crate::resource::Image;
use crate::sync::{Fence, Semaphore};
use crate::util::{find, lock};

/// How the application names its window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SurfaceKind {
    Xcb { connection: usize, window: u32 },
    Xlib { display: usize, window: u64 },
    Wayland { display: usize, surface: usize },
    Headless,
    /// The plane of display number `display` (see `crate::display`), at the size of its mode.
    Display { display: usize, extent: (u32, u32) },
}

pub struct Surface {
    pub kind: SurfaceKind,
}

impl Drop for Surface {
    fn drop(&mut self) {
        let presenter = lock(&PRESENTER).clone();
        if let Some(p) = presenter {
            p.forget(&self.kind);
        }
    }
}

np_handle!(Surface, VkSurfaceKHR);

const SRGB: VkColorSpaceKHR = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;

/// The color spaces a surface format is offered with once `VK_EXT_swapchain_colorspace` is enabled (the first is the
/// one every instance sees). The presented pixels are those of the format: the color space only tells the presenter
/// what they mean.
fn color_spaces(format: VkFormat) -> &'static [VkColorSpaceKHR] {
    match format {
        VK_FORMAT_B8G8R8A8_SRGB | VK_FORMAT_R8G8B8A8_SRGB => &[SRGB],
        VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_R8G8B8A8_UNORM => &[
            SRGB,
            VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT,
            VK_COLOR_SPACE_DCI_P3_NONLINEAR_EXT,
            VK_COLOR_SPACE_BT709_NONLINEAR_EXT,
            VK_COLOR_SPACE_ADOBERGB_NONLINEAR_EXT,
            VK_COLOR_SPACE_PASS_THROUGH_EXT,
        ],
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 => &[
            SRGB,
            VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT,
            VK_COLOR_SPACE_HDR10_ST2084_EXT,
            VK_COLOR_SPACE_HDR10_HLG_EXT,
            VK_COLOR_SPACE_DOLBYVISION_EXT,
            VK_COLOR_SPACE_BT709_NONLINEAR_EXT,
            VK_COLOR_SPACE_ADOBERGB_NONLINEAR_EXT,
            VK_COLOR_SPACE_PASS_THROUGH_EXT,
        ],
        VK_FORMAT_R16G16B16A16_SFLOAT => &[
            SRGB,
            VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT,
            VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT,
            VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT,
            VK_COLOR_SPACE_BT709_LINEAR_EXT,
            VK_COLOR_SPACE_BT2020_LINEAR_EXT,
            VK_COLOR_SPACE_HDR10_ST2084_EXT,
            VK_COLOR_SPACE_HDR10_HLG_EXT,
            VK_COLOR_SPACE_ADOBERGB_LINEAR_EXT,
            VK_COLOR_SPACE_PASS_THROUGH_EXT,
        ],
        _ => &[],
    }
}

/// The formats a surface offers, in the order they are listed (the first is the one an application takes by default).
pub const SURFACE_FORMATS: [VkFormat; 6] = [
    VK_FORMAT_B8G8R8A8_UNORM,
    VK_FORMAT_B8G8R8A8_SRGB,
    VK_FORMAT_R8G8B8A8_UNORM,
    VK_FORMAT_R8G8B8A8_SRGB,
    VK_FORMAT_A2B10G10R10_UNORM_PACK32,
    VK_FORMAT_R16G16B16A16_SFLOAT,
];

/// The (format, color space) pairs a surface offers; the other color spaces only when `colorspace` says the instance
/// enabled `VK_EXT_swapchain_colorspace`.
pub fn surface_formats(colorspace: bool) -> Vec<VkSurfaceFormatKHR> {
    let mut out = Vec::new();
    for &format in &SURFACE_FORMATS {
        let spaces = color_spaces(format);
        let spaces = if colorspace { spaces } else { &spaces[..1] };
        out.extend(spaces.iter().map(|&color_space| VkSurfaceFormatKHR { format, colorSpace: color_space }));
    }
    out
}

/// Whether a swapchain may have `format` in `color_space`.
pub fn color_space_supported(format: VkFormat, color_space: VkColorSpaceKHR) -> bool {
    color_spaces(format).contains(&color_space)
}

pub const SHARED_PRESENT_MODES: [VkPresentModeKHR; 2] = [VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR, VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR];

pub const PRESENT_MODES: [VkPresentModeKHR; 7] = [
    VK_PRESENT_MODE_IMMEDIATE_KHR,
    VK_PRESENT_MODE_MAILBOX_KHR,
    VK_PRESENT_MODE_FIFO_KHR,
    VK_PRESENT_MODE_FIFO_RELAXED_KHR,
    VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR,
    VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR,
    VK_PRESENT_MODE_FIFO_LATEST_READY_KHR,
];

pub fn is_shared_mode(mode: VkPresentModeKHR) -> bool {
    SHARED_PRESENT_MODES.contains(&mode)
}

/// The modes a swapchain created in `mode` can be switched among (`VkSurfacePresentModeCompatibilityKHR`): the images
/// of the shared modes are one image for ever, the others are rings, so the two groups do not mix. `mode` is listed
/// first.
pub fn compatible_present_modes(mode: VkPresentModeKHR) -> Vec<VkPresentModeKHR> {
    let mut modes = vec![mode];
    modes.extend(PRESENT_MODES.iter().copied().filter(|&m| m != mode && is_shared_mode(m) == is_shared_mode(mode)));
    modes
}

pub const MIN_IMAGES: u32 = 2;
pub const MAX_IMAGES: u32 = 8;

/// Every transform of the presentation (the presenter applies the one the swapchain asks for, see the module doc).
pub const SURFACE_TRANSFORMS: VkSurfaceTransformFlagsKHR = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
    | VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR
    | VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR
    | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR
    | VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_BIT_KHR
    | VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_90_BIT_KHR
    | VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_180_BIT_KHR
    | VK_SURFACE_TRANSFORM_HORIZONTAL_MIRROR_ROTATE_270_BIT_KHR
    | VK_SURFACE_TRANSFORM_INHERIT_BIT_KHR;

pub const COMPOSITE_ALPHAS: VkCompositeAlphaFlagsKHR =
    VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR | VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;

/// What a presentable image can be used for.
pub const SURFACE_USAGE: VkImageUsageFlags =
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

/// The ways a presented image is fitted to a window that has another size (`VK_KHR_surface_maintenance1`).
pub const PRESENT_SCALINGS: VkPresentScalingFlagsKHR = VK_PRESENT_SCALING_ONE_TO_ONE_BIT_KHR | VK_PRESENT_SCALING_ASPECT_RATIO_STRETCH_BIT_KHR | VK_PRESENT_SCALING_STRETCH_BIT_KHR;
pub const PRESENT_GRAVITIES: VkPresentGravityFlagsKHR = VK_PRESENT_GRAVITY_MIN_BIT_KHR | VK_PRESENT_GRAVITY_MAX_BIT_KHR | VK_PRESENT_GRAVITY_CENTERED_BIT_KHR;

/// One presented frame: tightly packed rows.
#[derive(Clone, Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub format: VkFormat,
    pub data: Vec<u8>,
    pub info: FrameInfo,
}

/// What the application asked the presentation engine to do with a frame (see the module doc).
#[derive(Clone, Debug)]
pub struct FrameInfo {
    pub color_space: VkColorSpaceKHR,
    /// The transform the application applied to the content, relative to the natural orientation of the display.
    pub pre_transform: VkSurfaceTransformFlagBitsKHR,
    pub composite_alpha: VkCompositeAlphaFlagBitsKHR,
    pub present_mode: VkPresentModeKHR,
    pub scaling: VkPresentScalingFlagsKHR,
    pub gravity_x: VkPresentGravityFlagsKHR,
    pub gravity_y: VkPresentGravityFlagsKHR,
    /// The rectangles that changed since the last present (`VK_KHR_incremental_present`); empty: the whole image.
    pub damage: Vec<VkRectLayerKHR>,
    /// The id the application gave the present (`VK_KHR_present_id`); 0: none.
    pub present_id: u64,
    /// What `vkSetHdrMetadataEXT` last said about the content of the swapchain.
    pub hdr: Option<HdrMetadata>,
}

/// `VkHdrMetadataEXT`: the mastering display and the content of an HDR swapchain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrMetadata {
    pub primaries: [(f32, f32); 3],
    pub white_point: (f32, f32),
    pub max_luminance: f32,
    pub min_luminance: f32,
    pub max_content_light_level: f32,
    pub max_frame_average_light_level: f32,
}

impl HdrMetadata {
    pub fn from_vk(m: &VkHdrMetadataEXT) -> HdrMetadata {
        let xy = |c: VkXYColorEXT| (c.x, c.y);
        HdrMetadata {
            primaries: [xy(m.displayPrimaryRed), xy(m.displayPrimaryGreen), xy(m.displayPrimaryBlue)],
            white_point: xy(m.whitePoint),
            max_luminance: m.maxLuminance,
            min_luminance: m.minLuminance,
            max_content_light_level: m.maxContentLightLevel,
            max_frame_average_light_level: m.maxFrameAverageLightLevel,
        }
    }
}

/// Receives presented frames. Implemented by the platform layer.
pub trait Presenter: Send + Sync {
    fn present(&self, surface: &Surface, frame: &Frame);
    /// Whether the presenter does anything with the frames of this kind of surface. A present that nobody sees is made without
    /// reading the frame back: the readback is a round trip to the GPU that stalls the queue for every frame.
    fn wants(&self, _kind: &SurfaceKind) -> bool {
        true
    }
    /// The surface of the application's window is destroyed: what the presenter keeps for it can go.
    fn forget(&self, _kind: &SurfaceKind) {}
}

static PRESENTER: Mutex<Option<Arc<dyn Presenter>>> = Mutex::new(None);

/// Registers (or removes) the presenter.
pub fn set_presenter(p: Option<Arc<dyn Presenter>>) {
    *lock(&PRESENTER) = p;
}

/// The registered presenter (one that serves some kinds of surface takes the one before it for the others).
pub fn presenter() -> Option<Arc<dyn Presenter>> {
    lock(&PRESENTER).clone()
}

/// What a `vkQueuePresentKHR` says about the present of one swapchain.
#[derive(Default)]
pub struct PresentArgs {
    /// `VkSwapchainPresentModeInfoKHR`: the mode this present switches the swapchain to.
    pub mode: Option<VkPresentModeKHR>,
    /// `VkPresentRegionsKHR`.
    pub damage: Vec<VkRectLayerKHR>,
    /// `VkPresentIdKHR` / `VkPresentId2KHR`.
    pub id: u64,
    /// `VkSwapchainPresentFenceInfoKHR`: signaled when the present is done.
    pub fence: Option<Arc<Fence>>,
    /// `VkPresentTimingInfoEXT`.
    pub timing: Option<present_timing::Request>,
}

struct State {
    /// Whether the application holds the image (acquired, not yet presented or released).
    acquired: Vec<bool>,
    next: usize,
    /// `oldSwapchain` of a newer swapchain: no image can be acquired any more.
    retired: bool,
    mode: VkPresentModeKHR,
    /// The id of the last present that has one (and is done).
    present_id: u64,
    /// The presents with an id whose frame nobody sees, in order, with the completion of the work before each: the id is done
    /// when the work is (see [`Swapchain::settle`]).
    unseen: VecDeque<(u64, FutureId)>,
    hdr: Option<HdrMetadata>,
}

/// Polls of the GPU process for presents nobody sees (`VK_TWILIGHT_EXEC_TIMES` prints them).
pub static PRESENT_POLLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub struct Swapchain {
    pub dev: Arc<Device>,
    pub surface: Arc<Surface>,
    pub extent: VkExtent2D,
    pub format: FormatInfo,
    pub color_space: VkColorSpaceKHR,
    pub flags: VkSwapchainCreateFlagsKHR,
    pub pre_transform: VkSurfaceTransformFlagBitsKHR,
    pub composite_alpha: VkCompositeAlphaFlagBitsKHR,
    pub scaling: VkPresentScalingFlagsKHR,
    pub gravity_x: VkPresentGravityFlagsKHR,
    pub gravity_y: VkPresentGravityFlagsKHR,
    /// The modes the swapchain can be switched among: its own, and `VkSwapchainPresentModesCreateInfoKHR`'s.
    pub modes: Vec<VkPresentModeKHR>,
    pub images: Vec<Arc<Image>>,
    textures: Vec<TextureId>,
    gpu_surface: SurfaceId,
    state: Mutex<State>,
    /// Signaled when an image is released or a present is done.
    changed: Condvar,
    pub last_frame: Mutex<Option<Frame>>,
    pub presents: AtomicU32,
    /// The virtual display's schedule and the results of `VK_EXT_present_timing`.
    pub timing: Timing,
    /// The markers and sleep mode of `VK_NV_low_latency2`.
    pub latency: Latency,
}

np_handle!(Swapchain, VkSwapchainKHR);

impl Swapchain {
    /// # Safety
    /// `ci` must be a valid create info whose surface handle is live.
    pub unsafe fn new(dev: &Arc<Device>, ci: &VkSwapchainCreateInfoKHR) -> Result<Arc<Swapchain>, VkResult> {
        let info = formats::format_info(ci.imageFormat).filter(|_| SURFACE_FORMATS.contains(&ci.imageFormat)).ok_or(VK_ERROR_FORMAT_NOT_SUPPORTED)?;
        // The pixels are those of the format: the color space tells the presenter what they mean, and only the pairs a
        // surface offers say something true.
        if !color_space_supported(ci.imageFormat, ci.imageColorSpace) {
            return Err(VK_ERROR_FORMAT_NOT_SUPPORTED);
        }
        // SAFETY: a valid chain.
        let (usage2, modes_info, scaling_info) = unsafe {
            (
                find::<VkImageUsageFlags2CreateInfoKHR>(ci.pNext),
                find::<VkSwapchainPresentModesCreateInfoKHR>(ci.pNext),
                find::<VkSwapchainPresentScalingCreateInfoKHR>(ci.pNext),
            )
        };
        let usage = usage2.map_or(ci.imageUsage, |u| u.usage as VkImageUsageFlags);
        // (An application that asks for no usage gets the one every swapchain has.)
        let usage = if usage == 0 { VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT } else { usage };
        if ci.imageExtent.width == 0 || ci.imageExtent.height == 0 || ci.imageArrayLayers != 1 {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        if !PRESENT_MODES.contains(&ci.presentMode) || ci.minImageCount > MAX_IMAGES {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        if ci.preTransform.count_ones() != 1 || ci.preTransform & SURFACE_TRANSFORMS == 0 || ci.compositeAlpha.count_ones() != 1 || ci.compositeAlpha & COMPOSITE_ALPHAS == 0 {
            return Err(VK_ERROR_INITIALIZATION_FAILED);
        }
        let mut modes = vec![ci.presentMode];
        if let Some(m) = modes_info {
            // SAFETY: the array has `presentModeCount` entries.
            for &mode in unsafe { crate::util::slice(m.pPresentModes, m.presentModeCount) } {
                if !modes.contains(&mode) && PRESENT_MODES.contains(&mode) {
                    modes.push(mode);
                }
            }
        }
        // A shared presentable image is the only image of its swapchain.
        let shared = is_shared_mode(ci.presentMode);
        let count = if shared { 1 } else { ci.minImageCount.clamp(MIN_IMAGES, MAX_IMAGES) };
        // SAFETY: a live surface handle.
        let surface = unsafe { Surface::arc_from_vk(ci.surface) };
        let gpu_surface = dev.adapter.create_surface(&SurfaceDesc { width: ci.imageExtent.width, height: ci.imageExtent.height, format: info.gpu });
        let mut flags = 0;
        if ci.flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR != 0 {
            flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        }
        if ci.flags & VK_SWAPCHAIN_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT_KHR != 0 {
            flags |= VK_IMAGE_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT;
        }
        if ci.flags & VK_SWAPCHAIN_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT != 0 {
            flags |= VK_IMAGE_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT;
        }
        let image_info = VkImageCreateInfo {
            flags,
            imageType: VK_IMAGE_TYPE_2D,
            format: ci.imageFormat,
            extent: VkExtent3D { width: ci.imageExtent.width, height: ci.imageExtent.height, depth: 1 },
            mipLevels: 1,
            arrayLayers: 1,
            samples: VK_SAMPLE_COUNT_1_BIT,
            tiling: VK_IMAGE_TILING_OPTIMAL,
            usage,
            sharingMode: ci.imageSharingMode,
            ..Default::default()
        };
        let mut images = Vec::new();
        let mut textures = Vec::new();
        for _ in 0..count {
            match Image::new_presentable(dev, &image_info) {
                Ok((image, tex)) => {
                    images.push(image);
                    textures.push(tex);
                }
                Err(e) => {
                    let mut stream = lock(&dev.stream);
                    for &t in &textures {
                        stream.release_after_submit(Resource::Texture(t));
                    }
                    dev.adapter.release_surface(gpu_surface);
                    return Err(e);
                }
            }
        }
        if ci.oldSwapchain.0 != 0 {
            // SAFETY: a live swapchain handle.
            unsafe { Swapchain::from_vk(ci.oldSwapchain) }.retire();
        }
        Ok(Arc::new(Swapchain {
            dev: dev.clone(),
            surface,
            extent: ci.imageExtent,
            format: info,
            color_space: ci.imageColorSpace,
            flags: ci.flags,
            pre_transform: ci.preTransform,
            composite_alpha: ci.compositeAlpha,
            scaling: scaling_info.map_or(0, |s| s.scalingBehavior),
            gravity_x: scaling_info.map_or(0, |s| s.presentGravityX),
            gravity_y: scaling_info.map_or(0, |s| s.presentGravityY),
            modes,
            images,
            textures,
            gpu_surface,
            state: Mutex::new(State { acquired: vec![false; count as usize], next: 0, retired: false, mode: ci.presentMode, present_id: 0, unseen: VecDeque::new(), hdr: None }),
            changed: Condvar::new(),
            last_frame: Mutex::new(None),
            presents: AtomicU32::new(0),
            timing: Timing::for_device(&dev),
            latency: Latency::new(),
        }))
    }

    /// The swapchain is `oldSwapchain` of a newer one: its images that were acquired can still be presented, no more
    /// can be acquired.
    pub fn retire(&self) {
        lock(&self.state).retired = true;
        self.changed.notify_all();
    }

    /// Whether a newer swapchain replaced this one (`oldSwapchain`).
    pub fn is_retired(&self) -> bool {
        lock(&self.state).retired
    }

    /// Whether the swapchain presents one shared image.
    pub fn is_shared(&self) -> bool {
        self.images.len() == 1 && is_shared_mode(self.modes[0])
    }

    /// The present mode now in effect.
    pub fn present_mode(&self) -> VkPresentModeKHR {
        lock(&self.state).mode
    }

    /// `vkAcquireNextImageKHR`: hands out a free image (round-robin), waiting up to `timeout_ns` when the application
    /// holds them all (`VK_NOT_READY` for a timeout of 0, `VK_TIMEOUT` after waiting). The semaphore and the fence are
    /// signaled at once: the image is free of the presentation engine already.
    pub fn acquire(&self, timeout_ns: u64, semaphore: Option<&Arc<Semaphore>>, fence: Option<&Arc<Fence>>) -> (VkResult, u32) {
        let deadline = (timeout_ns != u64::MAX).then(|| Instant::now() + Duration::from_nanos(timeout_ns));
        let n = self.images.len();
        let mut st = lock(&self.state);
        let index = loop {
            if st.retired {
                return (VK_ERROR_OUT_OF_DATE_KHR, 0);
            }
            // The image of a shared present mode is always at the application's disposal.
            if self.is_shared() {
                break 0;
            }
            let start = st.next;
            if let Some(i) = (0..n).map(|k| (start + k) % n).find(|&i| !st.acquired[i]) {
                break i;
            }
            if timeout_ns == 0 {
                return (VK_NOT_READY, 0);
            }
            // The browser build has one thread: nobody can give an image back while this waits (and it has no condition
            // variables): the application holds them all.
            #[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
            {
                drop(st);
                if let Some(d) = deadline {
                    crate::clock::sleep(d.saturating_duration_since(Instant::now()));
                }
                return (VK_TIMEOUT, 0);
            }
            #[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
            {
                st = match deadline {
                    None => self.changed.wait(st).unwrap_or_else(|e| e.into_inner()),
                    Some(d) => {
                        let left = d.saturating_duration_since(Instant::now());
                        if left.is_zero() {
                            return (VK_TIMEOUT, 0);
                        }
                        self.changed.wait_timeout(st, left).unwrap_or_else(|e| e.into_inner()).0
                    }
                };
            }
        };
        st.acquired[index] = true;
        st.next = (index + 1) % n;
        drop(st);
        if let Some(s) = semaphore {
            s.signal(0);
        }
        if let Some(f) = fence {
            f.arm(&self.dev.adapter);
        }
        (VK_SUCCESS, index as u32)
    }

    /// `vkReleaseSwapchainImagesKHR`: gives back images that were acquired and are not going to be presented.
    pub fn release_images(&self, indices: &[u32]) -> VkResult {
        let mut st = lock(&self.state);
        for &i in indices {
            match st.acquired.get_mut(i as usize) {
                Some(a) => *a = false,
                None => return VK_ERROR_UNKNOWN,
            }
        }
        drop(st);
        self.changed.notify_all();
        VK_SUCCESS
    }

    /// Gives the image of the swapchain at `index` to `image`, an image made with `VkImageSwapchainCreateInfoKHR`
    /// (`VkBindImageMemorySwapchainInfoKHR`): both are views of one texture.
    pub fn bind_image(&self, image: &Arc<Image>, index: u32) -> VkResult {
        match self.textures.get(index as usize) {
            Some(&tex) => image.bind_texture(tex),
            None => VK_ERROR_UNKNOWN,
        }
    }

    /// Presents image `index`: the frame is read back and given to the presenter.
    pub fn present(&self, index: u32, args: PresentArgs) -> VkResult {
        let Some(&tex) = self.textures.get(index as usize) else { return VK_ERROR_OUT_OF_DATE_KHR };
        // No room for the results the present asks for: it is not made, and the image stays the application's.
        if let Some(t) = &args.timing {
            let r = self.timing.check_slot(t);
            if r != VK_SUCCESS {
                return r;
            }
        }
        // The image's rendering must have been submitted: it was, in queue order. (What was drawn through a view of another format
        // is in the texture of the view's alias until it is brought over.)
        if let Some(image) = self.images.get(index as usize).filter(|i| i.peer_group().is_some()) {
            let mut stream = lock(&self.dev.stream);
            let mut ex = Exec::new(&self.dev, &mut stream);
            ex.peer_in(image);
            ex.finish();
            stream.flush();
        }
        let mode = {
            let mut st = lock(&self.state);
            if let Some(m) = args.mode.filter(|m| self.modes.contains(m)) {
                st.mode = m;
            }
            st.mode
        };
        // (A presenter that does nothing with the frames of this surface, such as the one of a headless surface, gets no frame.)
        let seen = lock(&PRESENTER).as_ref().map_or(true, |p| p.wants(&self.surface.kind));
        if seen {
            let Presented::Readback(rb) = self.dev.adapter.present(self.gpu_surface, tex);
            match self.dev.adapter.wait(rb.future, u64::MAX) {
                WaitResult::Completed => {}
                WaitResult::Lost => return VK_ERROR_DEVICE_LOST,
                _ => return VK_ERROR_SURFACE_LOST_KHR,
            }
            let Some(raw) = self.dev.adapter.take_readback(rb.id) else { return VK_ERROR_SURFACE_LOST_KHR };
            let bytes_per_texel = self.format.texel_bytes as usize;
            let row = self.extent.width as usize * bytes_per_texel;
            let mut data = Vec::with_capacity(row * self.extent.height as usize);
            for y in 0..self.extent.height as usize {
                let s = y * rb.bytes_per_row as usize;
                match raw.get(s..s + row) {
                    Some(line) => data.extend_from_slice(line),
                    None => data.resize(data.len() + row, 0),
                }
            }
            let frame = Frame {
                width: self.extent.width,
                height: self.extent.height,
                format: self.format.vk,
                data,
                info: FrameInfo {
                    color_space: self.color_space,
                    pre_transform: self.pre_transform,
                    composite_alpha: self.composite_alpha,
                    present_mode: mode,
                    scaling: self.scaling,
                    gravity_x: self.gravity_x,
                    gravity_y: self.gravity_y,
                    damage: args.damage,
                    present_id: args.id,
                    hdr: lock(&self.state).hdr,
                },
            };
            let presenter = lock(&PRESENTER).clone();
            if let Some(p) = presenter {
                p.present(&self.surface, &frame);
            }
            *lock(&self.last_frame) = Some(frame);
        }
        self.presents.fetch_add(1, Ordering::Relaxed);
        // The virtual display times the present (a present that asks nothing of the timing is timed as well: the next
        // one is relative to it).
        let request = args.timing.unwrap_or(present_timing::Request { present_id: args.id, ..Default::default() });
        if let Err(e) = self.timing.schedule(mode, &request, present_timing::now()) {
            return e;
        }
        // The image is the presentation engine's no more (the shared one never was).
        {
            let mut st = lock(&self.state);
            if !self.is_shared() {
                st.acquired[index as usize] = false;
            }
            if seen {
                if args.id > st.present_id {
                    st.present_id = args.id;
                }
            } else {
                // (Everything submitted so far is done when the present is: the present is done when the GPU is done with the work
                // before it.)
                st.unseen.push_back((args.id, self.dev.adapter.on_submitted_work_done()));
            }
        }
        self.changed.notify_all();
        if !seen {
            let r = self.throttle();
            if r != VK_SUCCESS {
                return r;
            }
        }
        // Everything submitted so far is done when the present is.
        if let Some(f) = args.fence {
            f.arm(&self.dev.adapter);
        }
        VK_SUCCESS
    }

    /// `vkSetHdrMetadataEXT`.
    pub fn set_hdr_metadata(&self, m: HdrMetadata) {
        lock(&self.state).hdr = Some(m);
    }

    /// A present that nobody sees does not wait for the GPU: the application is let ahead of it by this many frames, as it is by the
    /// images of a swapchain that the display holds.
    const UNSEEN_AHEAD: usize = 3;

    /// Waits while more presents than [`Self::UNSEEN_AHEAD`] are still to be done by the GPU.
    fn throttle(&self) -> VkResult {
        loop {
            let oldest = {
                let mut st = lock(&self.state);
                self.settle(&mut st);
                match st.unseen.front() {
                    Some(&(_, f)) if st.unseen.len() > Self::UNSEEN_AHEAD => f,
                    _ => return VK_SUCCESS,
                }
            };
            // (Deferred waits, `gpu::defer`: the present is done, and its caller awaits the future before it returns.)
            if gpu::defer_active() && !self.dev.adapter.poll(oldest) {
                gpu::defer_after(oldest.0);
                return VK_SUCCESS;
            }
            match self.dev.adapter.wait(oldest, u64::MAX) {
                WaitResult::Completed => {}
                WaitResult::Lost => return VK_ERROR_DEVICE_LOST,
                _ => return VK_SUCCESS,
            }
        }
    }

    /// Counts the presents whose frame nobody sees as done when the GPU is done with the work before them.
    fn settle(&self, st: &mut State) {
        while let Some(&(id, f)) = st.unseen.front() {
            PRESENT_POLLS.fetch_add(1, Ordering::Relaxed);
            if !self.dev.adapter.poll(f) {
                break;
            }
            self.dev.adapter.release_future(f);
            st.unseen.pop_front();
            st.present_id = st.present_id.max(id);
        }
    }

    /// `vkWaitForPresentKHR`: waits until the present with `id` (or a later one) is done.
    ///
    /// A present is done when the GPU has finished the work before it, so the wait is a wait for the GPU future of the
    /// oldest present still to be done (`GraphicsAdapter::wait`: Dawn blocks, the browser suspends on JSPI or defers),
    /// made without the state's lock (a present from another thread may come meanwhile). Only when the present is not
    /// made yet does it wait for another thread to make it (the condition variable). Before, every wait went through the
    /// condition variable and its timed steps, which panic in the browser build (wasm32-unknown-unknown has neither
    /// thread sleeps nor condition variables) and could not see the GPU finish anyway: nothing runs the page's event
    /// loop, which completes the future, while the thread sleeps.
    pub fn wait_for_present(&self, id: u64, timeout_ns: u64) -> VkResult {
        let deadline = (timeout_ns != u64::MAX).then(|| Instant::now() + Duration::from_nanos(timeout_ns));
        loop {
            let mut st = lock(&self.state);
            self.settle(&mut st);
            if st.present_id >= id {
                return VK_SUCCESS;
            }
            if st.retired {
                return VK_ERROR_OUT_OF_DATE_KHR;
            }
            let left = deadline.map(|d| d.saturating_duration_since(Instant::now()));
            if left.is_some_and(|l| l.is_zero()) {
                return VK_TIMEOUT;
            }
            let left_ns = left.map_or(u64::MAX, |l| u64::try_from(l.as_nanos()).unwrap_or(u64::MAX - 1));
            if let Some(&(_, f)) = st.unseen.front() {
                // The oldest present to be done: its future stays alive while it is in `unseen`, which only `settle`
                // (after the future completed) and the drop of the swapchain empty.
                drop(st);
                // (Deferred waits, `gpu::defer`: the command returns early and runs again once the future completes.)
                if gpu::defer_active() && !self.dev.adapter.poll(f) {
                    gpu::defer_wait(f.0);
                    return VK_TIMEOUT;
                }
                match self.dev.adapter.wait(f, left_ns) {
                    WaitResult::Completed | WaitResult::TimedOut => continue,
                    WaitResult::Lost => return VK_ERROR_DEVICE_LOST,
                    // Outside a scope that may block (a browser call without JSPI): the present is not done yet.
                    WaitResult::WouldBlock => return VK_TIMEOUT,
                }
            }
            // Not presented yet: only another thread can present it.
            #[cfg(all(target_arch = "wasm32", not(target_os = "linux")))]
            {
                // The browser build has one thread: no present can come while this waits. A timeout is slept out (the
                // page's event loop runs meanwhile); a wait without one would never end, and answers at once instead.
                drop(st);
                if let Some(l) = left {
                    crate::clock::sleep(l);
                }
                return VK_TIMEOUT;
            }
            #[cfg(not(all(target_arch = "wasm32", not(target_os = "linux"))))]
            drop(match left {
                None => self.changed.wait(st).unwrap_or_else(|e| e.into_inner()),
                Some(l) => self.changed.wait_timeout(st, l).unwrap_or_else(|e| e.into_inner()).0,
            });
        }
    }
}

impl Drop for Swapchain {
    fn drop(&mut self) {
        for (_, f) in lock(&self.state).unseen.drain(..) {
            self.dev.adapter.release_future(f);
        }
        let mut stream = lock(&self.dev.stream);
        for &t in &self.textures {
            stream.release_after_submit(Resource::Texture(t));
        }
        self.dev.adapter.release_surface(self.gpu_surface);
    }
}

/// The WebGPU format of a surface format (for tests and capability queries).
pub fn surface_texture_format(f: VkFormat) -> Option<gpu::TextureFormat> {
    SURFACE_FORMATS.contains(&f).then(|| formats::format_info(f)).flatten().map(|i| i.gpu)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::test_device;

    /// The tests that install a presenter take turns: it is the process's.
    static PRESENTER_TESTS: Mutex<()> = Mutex::new(());

    fn create_info(extent: (u32, u32), format: VkFormat, surface: &Arc<Surface>) -> VkSwapchainCreateInfoKHR {
        VkSwapchainCreateInfoKHR {
            surface: surface.clone().into_vk(),
            minImageCount: 3,
            imageFormat: format,
            imageExtent: VkExtent2D { width: extent.0, height: extent.1 },
            imageArrayLayers: 1,
            imageUsage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            preTransform: VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            compositeAlpha: VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            presentMode: VK_PRESENT_MODE_FIFO_KHR,
            ..Default::default()
        }
    }

    #[test]
    fn images_are_handed_out_round_robin() {
        let dev = test_device();
        let surface = Arc::new(Surface { kind: SurfaceKind::Headless });
        let ci = create_info((64, 32), VK_FORMAT_B8G8R8A8_UNORM, &surface);
        let sc = unsafe { Swapchain::new(&dev, &ci) }.unwrap();
        assert_eq!(sc.images.len(), 3);
        let sem = Semaphore::new(false, 0);
        let first = sc.acquire(0, Some(&sem), None);
        assert_eq!(first, (VK_SUCCESS, 0));
        assert!(sem.ready(0));
        let order: Vec<u32> = (0..2).map(|_| sc.acquire(0, None, None).1).collect();
        assert_eq!(order, vec![1, 2]);
        // All three are held: nothing to acquire until one is given back.
        assert_eq!(sc.acquire(0, None, None).0, VK_NOT_READY);
        assert_eq!(sc.acquire(1_000_000, None, None).0, VK_TIMEOUT);
        assert_eq!(sc.release_images(&[1]), VK_SUCCESS);
        assert_eq!(sc.acquire(0, None, None), (VK_SUCCESS, 1));
        unsafe { Surface::destroy_vk(ci.surface) };
    }

    #[test]
    fn unsupported_formats_and_sizes_are_rejected() {
        let dev = test_device();
        let surface = Arc::new(Surface { kind: SurfaceKind::Headless });
        let mut ci = create_info((64, 32), VK_FORMAT_R32G32B32A32_SFLOAT, &surface);
        assert_eq!(unsafe { Swapchain::new(&dev, &ci) }.err(), Some(VK_ERROR_FORMAT_NOT_SUPPORTED));
        ci.imageFormat = VK_FORMAT_B8G8R8A8_UNORM;
        ci.imageColorSpace = VK_COLOR_SPACE_HDR10_ST2084_EXT;
        assert_eq!(unsafe { Swapchain::new(&dev, &ci) }.err(), Some(VK_ERROR_FORMAT_NOT_SUPPORTED));
        ci.imageColorSpace = SRGB;
        ci.imageExtent.width = 0;
        assert!(unsafe { Swapchain::new(&dev, &ci) }.is_err());
        unsafe { Surface::destroy_vk(ci.surface) };
    }

    #[test]
    fn presenting_gives_the_presenter_a_frame() {
        struct Sink(Mutex<Vec<(u32, u32, usize, u64)>>);
        impl Presenter for Sink {
            fn present(&self, _: &Surface, f: &Frame) {
                lock(&self.0).push((f.width, f.height, f.data.len(), f.info.present_id));
            }
        }
        let _turn = lock(&PRESENTER_TESTS);
        let sink = Arc::new(Sink(Mutex::new(Vec::new())));
        set_presenter(Some(sink.clone()));
        let dev = test_device();
        let surface = Arc::new(Surface { kind: SurfaceKind::Headless });
        // (The presenter is the process's: the frames of the other tests, of other sizes, reach it too.)
        let ci = create_info((23, 7), VK_FORMAT_B8G8R8A8_UNORM, &surface);
        let sc = unsafe { Swapchain::new(&dev, &ci) }.unwrap();
        let (_, i) = sc.acquire(0, None, None);
        assert_eq!(sc.present(i, PresentArgs { id: 7, ..Default::default() }), VK_SUCCESS);
        set_presenter(None);
        let mine: Vec<_> = lock(&sink.0).iter().copied().filter(|f| f.0 == 23).collect();
        assert_eq!(mine, vec![(23, 7, 23 * 7 * 4, 7)]);
        assert_eq!(sc.wait_for_present(7, 0), VK_SUCCESS);
        assert_eq!(sc.wait_for_present(8, 0), VK_TIMEOUT);
        assert_eq!(sc.present(99, PresentArgs::default()), VK_ERROR_OUT_OF_DATE_KHR);
        unsafe { Surface::destroy_vk(ci.surface) };
    }

    #[test]
    fn a_presenter_that_wants_no_frames_gets_none_and_the_ids_are_still_done() {
        struct Blind(AtomicU32);
        impl Presenter for Blind {
            fn wants(&self, _: &SurfaceKind) -> bool {
                false
            }
            fn present(&self, _: &Surface, _: &Frame) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let _turn = lock(&PRESENTER_TESTS);
        let blind = Arc::new(Blind(AtomicU32::new(0)));
        set_presenter(Some(blind.clone()));
        let dev = test_device();
        let surface = Arc::new(Surface { kind: SurfaceKind::Headless });
        let ci = create_info((29, 5), VK_FORMAT_B8G8R8A8_UNORM, &surface);
        let sc = unsafe { Swapchain::new(&dev, &ci) }.unwrap();
        // More presents than the application is let ahead of the GPU: each is made, the images come back at once.
        for id in 1..=(Swapchain::UNSEEN_AHEAD as u64 + 3) {
            let (r, i) = sc.acquire(0, None, None);
            assert_eq!(r, VK_SUCCESS);
            assert_eq!(sc.present(i, PresentArgs { id, ..Default::default() }), VK_SUCCESS);
        }
        set_presenter(None);
        assert_eq!(blind.0.load(Ordering::Relaxed), 0);
        assert!(lock(&sc.last_frame).is_none());
        assert_eq!(sc.presents.load(Ordering::Relaxed), Swapchain::UNSEEN_AHEAD as u32 + 3);
        let last = Swapchain::UNSEEN_AHEAD as u64 + 3;
        assert_eq!(sc.wait_for_present(last, 0), VK_SUCCESS);
        assert_eq!(sc.wait_for_present(last + 1, 0), VK_TIMEOUT);
        unsafe { Surface::destroy_vk(ci.surface) };
    }

    #[test]
    fn what_was_written_through_a_view_of_another_format_reaches_the_texture_before_it_is_presented() {
        use crate::memory::DeviceMemory;
        use crate::resource::{Buffer, ImageView};
        let (dev, null) = crate::testutil::test_device_null();
        let surface = Arc::new(Surface { kind: SurfaceKind::Headless });
        let mut ci = create_info((4, 4), VK_FORMAT_B8G8R8A8_UNORM, &surface);
        ci.flags = VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
        ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        let sc = unsafe { Swapchain::new(&dev, &ci) }.unwrap();
        let (_, i) = sc.acquire(0, None, None);
        let (image, texture) = (sc.images[i as usize].clone(), sc.textures[i as usize]);
        let mut vci: VkImageViewCreateInfo = unsafe { std::mem::zeroed() };
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = VK_FORMAT_R8G8B8A8_UNORM;
        vci.subresourceRange = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: 0, levelCount: 1, baseArrayLayer: 0, layerCount: 1 };
        let alias = ImageView::new(&image, &vci).unwrap().alias.clone().expect("the channel order is not the texture's");
        let src = Buffer::new(&dev, 4096, VK_BUFFER_USAGE_TRANSFER_SRC_BIT).unwrap();
        assert_eq!(src.bind(DeviceMemory::new(4096, 1), 0), VK_SUCCESS);
        let region = VkBufferImageCopy {
            bufferOffset: 0,
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: VkImageSubresourceLayers { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, mipLevel: 0, baseArrayLayer: 0, layerCount: 1 },
            imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
            imageExtent: VkExtent3D { width: 4, height: 4, depth: 1 },
        };
        {
            let mut stream = lock(&dev.stream);
            let mut ex = Exec::new(&dev, &mut stream);
            ex.run(&[crate::command::Cmd::CopyBufferToImage { src, dst: alias, regions: vec![region] }]);
            ex.finish();
            stream.flush();
        }
        null.clear_submitted();
        assert_eq!(sc.present(i, PresentArgs::default()), VK_SUCCESS);
        let into_texture = |t: TextureId| null.submitted().iter().flat_map(|l| l.commands.iter()).filter(|c| matches!(c, gpu::Command::CopyBufferToTexture { dst, .. } if dst.texture == t)).count();
        assert_eq!(into_texture(texture), 1);
        // Once they agree nothing is copied.
        null.clear_submitted();
        assert_eq!(sc.present(i, PresentArgs::default()), VK_SUCCESS);
        assert_eq!(into_texture(texture), 0);
        unsafe { Surface::destroy_vk(ci.surface) };
    }

    #[test]
    fn a_retired_swapchain_hands_out_no_more_images_but_presents_the_ones_it_gave() {
        let dev = test_device();
        let surface = Arc::new(Surface { kind: SurfaceKind::Headless });
        let ci = create_info((16, 8), VK_FORMAT_B8G8R8A8_UNORM, &surface);
        let old = unsafe { Swapchain::new(&dev, &ci) }.unwrap();
        let (_, i) = old.acquire(0, None, None);
        let mut next = ci;
        next.oldSwapchain = old.clone().into_vk();
        let new = unsafe { Swapchain::new(&dev, &next) }.unwrap();
        assert_eq!(old.acquire(0, None, None).0, VK_ERROR_OUT_OF_DATE_KHR);
        assert_eq!(old.present(i, PresentArgs::default()), VK_SUCCESS);
        assert_eq!(new.acquire(0, None, None).0, VK_SUCCESS);
        unsafe { Surface::destroy_vk(ci.surface) };
    }

    #[test]
    fn a_shared_present_mode_has_one_image_that_is_always_acquirable() {
        let dev = test_device();
        let surface = Arc::new(Surface { kind: SurfaceKind::Headless });
        let mut ci = create_info((16, 8), VK_FORMAT_B8G8R8A8_UNORM, &surface);
        ci.presentMode = VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR;
        let sc = unsafe { Swapchain::new(&dev, &ci) }.unwrap();
        assert_eq!(sc.images.len(), 1);
        assert_eq!(sc.acquire(0, None, None), (VK_SUCCESS, 0));
        assert_eq!(sc.acquire(0, None, None), (VK_SUCCESS, 0));
        assert_eq!(sc.present(0, PresentArgs::default()), VK_SUCCESS);
        assert_eq!(compatible_present_modes(VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR), vec![VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR, VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR]);
        unsafe { Surface::destroy_vk(ci.surface) };
    }
}
