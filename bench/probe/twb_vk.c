/* VK_LAYER_TWB_probe: the Vulkan frame probe (the counterpart of twb_gl.c).
 *
 *  - vkQueuePresentKHR: a timestamp per presented frame (twb_frames.h) and, at the frame TWB_SHOT, a picture of the
 *    swapchain image (copied to a host buffer on the presenting queue; B8G8R8A8 / R8G8B8A8 swapchains).
 *  - TWB_HEADLESS=1: vkCreate{Xcb,Xlib,Wayland}SurfaceKHR make a VK_EXT_headless_surface instead and the presentation-support
 *    queries say yes. The game keeps its window (events, size) but nothing is presented to a display server that cannot take
 *    GPU images (Xvfb has no DRI3), identically on every driver. VK_EXT_headless_surface is added to the instance extensions.
 *    The surface formats of a headless surface are listed with B8G8R8A8_SRGB first on every driver (added where the driver's list lacks it:
 *    applications that take the first format, such as wgpu's, then render the same on both targets).
 *  - A driver without VK_EXT_headless_surface (NVIDIA's) cannot take a headless surface either, and Xvfb gives it nothing to present to:
 *    the layer then owns the whole window-system side itself (`fake_wsi`): surfaces are handles of its own, the surface queries answer
 *    from fixed tables (B8G8R8A8_SRGB first, all present modes, the size the swapchain asks for), and a swapchain is a ring of ordinary
 *    device images. vkAcquireNextImageKHR hands out the next free image once the work that last presented it has finished (the
 *    throttle a real swapchain gives), signalling the semaphore / fence from a queue of the layer's own (one queue added to the
 *    device's first family at vkCreateDevice); vkQueuePresentKHR waits the application's semaphores on that queue and returns. Nothing
 *    is shown, and the game is paced by its GPU work alone, as with an immediate present mode on a display. TWB_FAKE_WSI=1 (with
 *    TWB_HEADLESS=1) takes this path on any driver.
 *  - TWB_PRESENT_MODE=immediate|mailbox|fifo: the swapchain's present mode (when the surface supports it).
 */
#define _GNU_SOURCE
#define VK_NO_PROTOTYPES
#include <pthread.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include "twb_frames.h"

#define EXPORT __attribute__((visibility("default")))

static int headless;
static int fake_wsi;
static VkPresentModeKHR force_mode = (VkPresentModeKHR)-1;

typedef struct inst {
    struct inst *next;
    void *key;
    VkInstance handle;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkCreateHeadlessSurfaceEXT CreateHeadlessSurfaceEXT;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR GetSurfaceCaps;
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR GetPresentModes;
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR GetSurfaceFormats;
    PFN_vkGetPhysicalDeviceSurfaceFormats2KHR GetSurfaceFormats2;
    int has_headless;
} inst_t;

typedef struct swap {
    struct swap *next;
    VkSwapchainKHR handle;
    VkFormat format;
    VkExtent2D extent;
    uint32_t count;
    VkImage images[16];
    int can_copy;
    /* fake_wsi: the images are the layer's own */
    int fake;
    VkDeviceMemory memory[16];
    VkFence done[16];      /* signalled when the work that presented the image has finished */
    uint8_t acquired[16];  /* handed to the application, not presented yet */
    uint8_t pending[16];   /* presented: `done` will be signalled */
    uint32_t ring;         /* where the next acquire starts looking */
} swap_t;

typedef struct dev {
    struct dev *next;
    void *key;
    VkDevice handle;
    VkPhysicalDevice phys;
    inst_t *inst;
    PFN_vkGetDeviceProcAddr gdpa;
    PFN_vkDestroyDevice DestroyDevice;
    PFN_vkDeviceWaitIdle DeviceWaitIdle;
    PFN_vkGetDeviceQueue GetDeviceQueue;
    PFN_vkGetDeviceQueue2 GetDeviceQueue2;
    PFN_vkCreateSwapchainKHR CreateSwapchainKHR;
    PFN_vkDestroySwapchainKHR DestroySwapchainKHR;
    PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR;
    PFN_vkQueuePresentKHR QueuePresentKHR;
    PFN_vkCreateBuffer CreateBuffer;
    PFN_vkDestroyBuffer DestroyBuffer;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
    PFN_vkAllocateMemory AllocateMemory;
    PFN_vkFreeMemory FreeMemory;
    PFN_vkBindBufferMemory BindBufferMemory;
    PFN_vkMapMemory MapMemory;
    PFN_vkUnmapMemory UnmapMemory;
    PFN_vkCreateCommandPool CreateCommandPool;
    PFN_vkDestroyCommandPool DestroyCommandPool;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
    PFN_vkBeginCommandBuffer BeginCommandBuffer;
    PFN_vkEndCommandBuffer EndCommandBuffer;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer;
    PFN_vkQueueSubmit QueueSubmit;
    PFN_vkCreateFence CreateFence;
    PFN_vkDestroyFence DestroyFence;
    PFN_vkWaitForFences WaitForFences;
    PFN_vkCreateSemaphore CreateSemaphore;
    PFN_vkDestroySemaphore DestroySemaphore;
    PFN_vkCreateImage CreateImage;
    PFN_vkDestroyImage DestroyImage;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
    PFN_vkBindImageMemory BindImageMemory;
    PFN_vkResetFences ResetFences;
    PFN_vkAcquireNextImageKHR AcquireNextImageKHR;
    PFN_vkAcquireNextImage2KHR AcquireNextImage2KHR;
    VkQueue xq; /* fake_wsi: the layer's own queue (semaphore signals, present waits), under xq_lock */
    pthread_mutex_t xq_lock;
    swap_t *swaps;
    struct qf {
        VkQueue q;
        uint32_t family;
    } queues[32];
    int nqueues;
    char name[256];
} dev_t_;

static inst_t *insts;
static dev_t_ *devs;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static void *key_of(const void *h)
{
    return *(void *const *)h;
}

static inst_t *inst_by_key(void *k)
{
    pthread_mutex_lock(&lock);
    inst_t *i = insts;
    while (i && i->key != k)
        i = i->next;
    pthread_mutex_unlock(&lock);
    return i;
}

static dev_t_ *dev_by_key(void *k)
{
    pthread_mutex_lock(&lock);
    dev_t_ *d = devs;
    while (d && d->key != k)
        d = d->next;
    pthread_mutex_unlock(&lock);
    return d;
}

static void load_env(void)
{
    static int done;
    if (done)
        return;
    done = 1;
    if (getenv("TWB_OUT"))
        twb_init("vk");
    headless = (int)twb_env_long("TWB_HEADLESS", 0);
    if (headless && twb_env_long("TWB_FAKE_WSI", 0)) { /* the layer's own window system even where the driver has headless surfaces (tests) */
        headless = 0;
        fake_wsi = 1;
    }
    const char *m = getenv("TWB_PRESENT_MODE");
    if (m) {
        if (!strcmp(m, "immediate"))
            force_mode = VK_PRESENT_MODE_IMMEDIATE_KHR;
        else if (!strcmp(m, "mailbox"))
            force_mode = VK_PRESENT_MODE_MAILBOX_KHR;
        else if (!strcmp(m, "fifo"))
            force_mode = VK_PRESENT_MODE_FIFO_KHR;
    }
}

/* ---- instance ---- */

/* Whether the drivers list the instance extension `name`. (The loader accepts an extension that a layer adds to vkCreateInstance
 * even when no driver has it, and then a surface made with it is one that the driver cannot use.) */
static int driver_instance_ext(PFN_vkGetInstanceProcAddr gipa, const char *name)
{
    PFN_vkEnumerateInstanceExtensionProperties list = (PFN_vkEnumerateInstanceExtensionProperties)gipa(NULL, "vkEnumerateInstanceExtensionProperties");
    uint32_t n = 0;
    if (!list || list(NULL, &n, NULL) != VK_SUCCESS)
        return 1; /* cannot tell: try it */
    VkExtensionProperties *p = calloc(n + 1, sizeof *p);
    int found = 0;
    if (!p)
        return 1;
    if (list(NULL, &n, p) == VK_SUCCESS)
        for (uint32_t k = 0; k < n; k++)
            if (!strcmp(p[k].extensionName, name))
                found = 1;
    free(p);
    return found;
}

static VkLayerInstanceCreateInfo *find_inst_link(const VkInstanceCreateInfo *ci)
{
    VkLayerInstanceCreateInfo *l = (VkLayerInstanceCreateInfo *)ci->pNext;
    while (l && !(l->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && l->function == VK_LAYER_LINK_INFO))
        l = (VkLayerInstanceCreateInfo *)l->pNext;
    return l;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_CreateInstance(const VkInstanceCreateInfo *ci, const VkAllocationCallbacks *ac, VkInstance *out)
{
    load_env();
    VkLayerInstanceCreateInfo *link = find_inst_link(ci);
    if (!link)
        return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    if (!create)
        return VK_ERROR_INITIALIZATION_FAILED;

    if (headless && !driver_instance_ext(gipa, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME)) {
        twb_log("the driver has no VK_EXT_headless_surface: the layer provides the window system itself");
        headless = 0;
        fake_wsi = 1;
    }
    VkInstanceCreateInfo ci2 = *ci;
    const char **names = NULL;
    int added = 0;
    if (headless) {
        int have = 0;
        for (uint32_t i = 0; i < ci->enabledExtensionCount; i++)
            if (!strcmp(ci->ppEnabledExtensionNames[i], VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME))
                have = 1;
        names = malloc((ci->enabledExtensionCount + 2) * sizeof *names);
        for (uint32_t i = 0; i < ci->enabledExtensionCount; i++)
            names[i] = ci->ppEnabledExtensionNames[i];
        ci2.enabledExtensionCount = ci->enabledExtensionCount;
        if (!have) {
            names[ci2.enabledExtensionCount++] = VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME;
            added = 1;
        }
        ci2.ppEnabledExtensionNames = names;
    }
    VkResult r = create(&ci2, ac, out);
    if (r != VK_SUCCESS && added) {
        twb_log("instance creation with VK_EXT_headless_surface failed (%d): the layer provides the window system itself", r);
        headless = 0;
        fake_wsi = 1;
        r = create(ci, ac, out);
    }
    free(names);
    if (r != VK_SUCCESS)
        return r;

    inst_t *i = calloc(1, sizeof *i);
    i->handle = *out;
    i->key = key_of(*out);
    i->gipa = gipa;
    i->DestroyInstance = (PFN_vkDestroyInstance)gipa(*out, "vkDestroyInstance");
    i->CreateHeadlessSurfaceEXT = (PFN_vkCreateHeadlessSurfaceEXT)gipa(*out, "vkCreateHeadlessSurfaceEXT");
    i->GetPhysicalDeviceProperties = (PFN_vkGetPhysicalDeviceProperties)gipa(*out, "vkGetPhysicalDeviceProperties");
    i->GetPhysicalDeviceMemoryProperties = (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(*out, "vkGetPhysicalDeviceMemoryProperties");
    i->GetSurfaceCaps = (PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR)gipa(*out, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    i->GetPresentModes = (PFN_vkGetPhysicalDeviceSurfacePresentModesKHR)gipa(*out, "vkGetPhysicalDeviceSurfacePresentModesKHR");
    i->GetSurfaceFormats = (PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)gipa(*out, "vkGetPhysicalDeviceSurfaceFormatsKHR");
    i->GetSurfaceFormats2 = (PFN_vkGetPhysicalDeviceSurfaceFormats2KHR)gipa(*out, "vkGetPhysicalDeviceSurfaceFormats2KHR");
    i->has_headless = i->CreateHeadlessSurfaceEXT != NULL;
    if (headless && !i->has_headless) {
        twb_log("vkCreateHeadlessSurfaceEXT is not available: the layer provides the window system itself");
        headless = 0;
        fake_wsi = 1;
    }
    pthread_mutex_lock(&lock);
    i->next = insts;
    insts = i;
    pthread_mutex_unlock(&lock);
    twb_log("layer on instance, headless=%d", headless);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL hook_DestroyInstance(VkInstance instance, const VkAllocationCallbacks *ac)
{
    inst_t *i = inst_by_key(key_of(instance));
    if (!i)
        return;
    PFN_vkDestroyInstance destroy = i->DestroyInstance;
    pthread_mutex_lock(&lock);
    for (inst_t **p = &insts; *p; p = &(*p)->next)
        if (*p == i) {
            *p = i->next;
            break;
        }
    pthread_mutex_unlock(&lock);
    free(i);
    destroy(instance, ac);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_CreateAnySurface(VkInstance instance, const void *ci, const VkAllocationCallbacks *ac, VkSurfaceKHR *out)
{
    inst_t *i = inst_by_key(key_of(instance));
    (void)ci;
    VkHeadlessSurfaceCreateInfoEXT h = {.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT};
    twb_log("window-system surface replaced by a headless one");
    return i->CreateHeadlessSurfaceEXT(instance, &h, ac, out);
}

/* Headless surfaces: the driver's own list of surface formats starts with whatever it likes (Mesa's headless WSI lists R8G8B8A8_UNORM and
 * B8G8R8A8_UNORM, no sRGB format at all; Twilight lists B8G8R8A8_UNORM, B8G8R8A8_SRGB, R8G8B8A8_UNORM and more), and an engine that takes
 * the first one (wgpu applications such as Veloren use formats[0]) renders into a different format on the two targets: sRGB on one and
 * UNORM on the other, so a different picture (a UNORM surface gets no gamma conversion: darker) and different work. A windowed Mesa surface
 * (X11, Wayland) does list B8G8R8A8_SRGB first, so B8G8R8A8_SRGB goes first on every driver, and a driver whose headless list lacks it gets
 * it added (Mesa's swapchain creation does not check the format against the surface's list); the rest keeps the driver's order. */
#define WANT_FORMAT VK_FORMAT_B8G8R8A8_SRGB

static uint32_t format_list_build(uint32_t n, const VkSurfaceFormatKHR *in, VkSurfaceFormatKHR *out)
{
    uint32_t m = 0;
    out[m++] = (VkSurfaceFormatKHR){WANT_FORMAT, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    for (uint32_t k = 0; k < n; k++)
        if (!(in[k].format == WANT_FORMAT && in[k].colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR))
            out[m++] = in[k];
    return m;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_GetSurfaceFormats(VkPhysicalDevice phys, VkSurfaceKHR surface, uint32_t *count, VkSurfaceFormatKHR *formats)
{
    inst_t *i = inst_by_key(key_of(phys));
    if (!i || !i->GetSurfaceFormats)
        return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t n = 0;
    VkResult r = i->GetSurfaceFormats(phys, surface, &n, NULL);
    if (r != VK_SUCCESS)
        return r;
    VkSurfaceFormatKHR *in = calloc(n + 1, sizeof *in), *out = calloc(n + 2, sizeof *out);
    if (!in || !out) {
        free(in);
        free(out);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    r = i->GetSurfaceFormats(phys, surface, &n, in);
    if (r == VK_SUCCESS || r == VK_INCOMPLETE) {
        uint32_t m = format_list_build(n, in, out);
        if (!formats) {
            *count = m;
            r = VK_SUCCESS;
        } else {
            uint32_t c = *count < m ? *count : m;
            memcpy(formats, out, c * sizeof *out);
            r = c < m ? VK_INCOMPLETE : VK_SUCCESS;
            *count = c;
        }
    }
    free(in);
    free(out);
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_GetSurfaceFormats2(VkPhysicalDevice phys, const VkPhysicalDeviceSurfaceInfo2KHR *info, uint32_t *count, VkSurfaceFormat2KHR *formats)
{
    inst_t *i = inst_by_key(key_of(phys));
    if (!i || !i->GetSurfaceFormats2)
        return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t n = 0;
    VkResult r = i->GetSurfaceFormats2(phys, info, &n, NULL);
    if (r != VK_SUCCESS)
        return r;
    VkSurfaceFormat2KHR *in2 = calloc(n + 1, sizeof *in2);
    VkSurfaceFormatKHR *in = calloc(n + 1, sizeof *in), *out = calloc(n + 2, sizeof *out);
    if (!in2 || !in || !out) {
        free(in2);
        free(in);
        free(out);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    for (uint32_t k = 0; k < n; k++)
        in2[k].sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR;
    r = i->GetSurfaceFormats2(phys, info, &n, in2);
    if (r == VK_SUCCESS || r == VK_INCOMPLETE) {
        for (uint32_t k = 0; k < n; k++)
            in[k] = in2[k].surfaceFormat;
        uint32_t m = format_list_build(n, in, out);
        if (!formats) {
            *count = m;
            r = VK_SUCCESS;
        } else {
            uint32_t c = *count < m ? *count : m;
            for (uint32_t k = 0; k < c; k++)
                formats[k].surfaceFormat = out[k];
            r = c < m ? VK_INCOMPLETE : VK_SUCCESS;
            *count = c;
        }
    }
    free(in2);
    free(in);
    free(out);
    return r;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL hook_PresentationSupport(VkPhysicalDevice phys, uint32_t family, void *a, unsigned long b)
{
    (void)phys;
    (void)family;
    (void)a;
    (void)b;
    return VK_TRUE;
}

static VKAPI_ATTR VkBool32 VKAPI_CALL hook_PresentationSupportWl(VkPhysicalDevice phys, uint32_t family, void *a)
{
    (void)phys;
    (void)family;
    (void)a;
    return VK_TRUE;
}

/* ---- fake_wsi: surfaces of the layer's own ---- */

typedef struct fsurf {
    uint32_t magic;
} fsurf_t;

static VKAPI_ATTR VkResult VKAPI_CALL hook_FakeCreateSurface(VkInstance instance, const void *ci, const VkAllocationCallbacks *ac, VkSurfaceKHR *out)
{
    (void)instance;
    (void)ci;
    (void)ac;
    fsurf_t *f = calloc(1, sizeof *f);
    if (!f)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    f->magic = 0x74776273;
    *out = (VkSurfaceKHR)f;
    twb_log("window-system surface replaced by one of the layer's own");
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL hook_FakeDestroySurface(VkInstance instance, VkSurfaceKHR surface, const VkAllocationCallbacks *ac)
{
    (void)instance;
    (void)ac;
    free((void *)surface);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_FakeSupport(VkPhysicalDevice phys, uint32_t family, VkSurfaceKHR surface, VkBool32 *supported)
{
    (void)phys;
    (void)family;
    (void)surface;
    *supported = VK_TRUE;
    return VK_SUCCESS;
}

static void fake_caps(VkSurfaceCapabilitiesKHR *c)
{
    *c = (VkSurfaceCapabilitiesKHR){
        .minImageCount = 2,
        .maxImageCount = 8,
        .currentExtent = {0xFFFFFFFFu, 0xFFFFFFFFu}, /* the swapchain's size decides */
        .minImageExtent = {1, 1},
        .maxImageExtent = {16384, 16384},
        .maxImageArrayLayers = 1,
        .supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR | VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
        .supportedUsageFlags = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
    };
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_FakeCaps(VkPhysicalDevice phys, VkSurfaceKHR surface, VkSurfaceCapabilitiesKHR *c)
{
    (void)phys;
    (void)surface;
    fake_caps(c);
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_FakeCaps2(VkPhysicalDevice phys, const VkPhysicalDeviceSurfaceInfo2KHR *info, VkSurfaceCapabilities2KHR *c)
{
    (void)phys;
    (void)info;
    fake_caps(&c->surfaceCapabilities);
    for (VkBaseOutStructure *o = c->pNext; o; o = o->pNext)
        if (o->sType == VK_STRUCTURE_TYPE_SURFACE_PROTECTED_CAPABILITIES_KHR)
            ((VkSurfaceProtectedCapabilitiesKHR *)o)->supportsProtected = VK_FALSE;
    return VK_SUCCESS;
}

static const VkSurfaceFormatKHR fake_formats[] = {
    {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
    {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
};
#define N_FAKE_FORMATS (sizeof fake_formats / sizeof *fake_formats)

static VKAPI_ATTR VkResult VKAPI_CALL hook_FakeFormats(VkPhysicalDevice phys, VkSurfaceKHR surface, uint32_t *count, VkSurfaceFormatKHR *formats)
{
    (void)phys;
    (void)surface;
    if (!formats) {
        *count = N_FAKE_FORMATS;
        return VK_SUCCESS;
    }
    uint32_t c = *count < N_FAKE_FORMATS ? *count : N_FAKE_FORMATS;
    memcpy(formats, fake_formats, c * sizeof *formats);
    *count = c;
    return c < N_FAKE_FORMATS ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_FakeFormats2(VkPhysicalDevice phys, const VkPhysicalDeviceSurfaceInfo2KHR *info, uint32_t *count, VkSurfaceFormat2KHR *formats)
{
    (void)phys;
    (void)info;
    if (!formats) {
        *count = N_FAKE_FORMATS;
        return VK_SUCCESS;
    }
    uint32_t c = *count < N_FAKE_FORMATS ? *count : N_FAKE_FORMATS;
    for (uint32_t k = 0; k < c; k++)
        formats[k].surfaceFormat = fake_formats[k];
    *count = c;
    return c < N_FAKE_FORMATS ? VK_INCOMPLETE : VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_FakeModes(VkPhysicalDevice phys, VkSurfaceKHR surface, uint32_t *count, VkPresentModeKHR *modes)
{
    static const VkPresentModeKHR all[] = {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_FIFO_KHR};
    (void)phys;
    (void)surface;
    if (!modes) {
        *count = 3;
        return VK_SUCCESS;
    }
    uint32_t c = *count < 3 ? *count : 3;
    memcpy(modes, all, c * sizeof *modes);
    *count = c;
    return c < 3 ? VK_INCOMPLETE : VK_SUCCESS;
}

/* ---- device ---- */

static VkLayerDeviceCreateInfo *find_dev_link(const VkDeviceCreateInfo *ci)
{
    VkLayerDeviceCreateInfo *l = (VkLayerDeviceCreateInfo *)ci->pNext;
    while (l && !(l->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && l->function == VK_LAYER_LINK_INFO))
        l = (VkLayerDeviceCreateInfo *)l->pNext;
    return l;
}

#define LOADDEV(name) d->name = (PFN_vk##name)gdpa(*out, "vk" #name)

static VKAPI_ATTR VkResult VKAPI_CALL hook_CreateDevice(VkPhysicalDevice phys, const VkDeviceCreateInfo *ci, const VkAllocationCallbacks *ac, VkDevice *out)
{
    VkLayerDeviceCreateInfo *link = find_dev_link(ci);
    inst_t *inst = inst_by_key(key_of(phys));
    if (!link || !inst)
        return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    PFN_vkCreateDevice create = (PFN_vkCreateDevice)gipa(inst->handle, "vkCreateDevice");
    /* fake_wsi: one more queue in the first family, for the layer's semaphore signals and present waits */
    VkDeviceCreateInfo dci = *ci;
    VkDeviceQueueCreateInfo *qs = NULL;
    float *prio = NULL;
    uint32_t xfamily = 0, xindex = 0;
    int extra = 0;
    if (fake_wsi && ci->queueCreateInfoCount > 0 && ci->pQueueCreateInfos[0].queueCount > 0) {
        qs = malloc(ci->queueCreateInfoCount * sizeof *qs);
        memcpy(qs, ci->pQueueCreateInfos, ci->queueCreateInfoCount * sizeof *qs);
        uint32_t n = qs[0].queueCount;
        prio = malloc((n + 1) * sizeof *prio);
        for (uint32_t k = 0; k < n; k++)
            prio[k] = qs[0].pQueuePriorities[k];
        prio[n] = 1.0f;
        qs[0].queueCount = n + 1;
        qs[0].pQueuePriorities = prio;
        xfamily = qs[0].queueFamilyIndex;
        xindex = n;
        dci.pQueueCreateInfos = qs;
        extra = 1;
    }
    VkResult r = create(phys, &dci, ac, out);
    if (r != VK_SUCCESS && extra) {
        twb_log("device creation with one more queue failed (%d): the application's first queue is shared", r);
        extra = 0;
        r = create(phys, ci, ac, out);
    }
    free(qs);
    free(prio);
    if (r != VK_SUCCESS)
        return r;
    dev_t_ *d = calloc(1, sizeof *d);
    d->handle = *out;
    d->key = key_of(*out);
    d->phys = phys;
    d->inst = inst;
    d->gdpa = gdpa;
    LOADDEV(DestroyDevice);
    LOADDEV(DeviceWaitIdle);
    LOADDEV(GetDeviceQueue);
    LOADDEV(GetDeviceQueue2);
    LOADDEV(CreateSwapchainKHR);
    LOADDEV(DestroySwapchainKHR);
    LOADDEV(GetSwapchainImagesKHR);
    LOADDEV(QueuePresentKHR);
    LOADDEV(CreateBuffer);
    LOADDEV(DestroyBuffer);
    LOADDEV(GetBufferMemoryRequirements);
    LOADDEV(AllocateMemory);
    LOADDEV(FreeMemory);
    LOADDEV(BindBufferMemory);
    LOADDEV(MapMemory);
    LOADDEV(UnmapMemory);
    LOADDEV(CreateCommandPool);
    LOADDEV(DestroyCommandPool);
    LOADDEV(AllocateCommandBuffers);
    LOADDEV(BeginCommandBuffer);
    LOADDEV(EndCommandBuffer);
    LOADDEV(CmdPipelineBarrier);
    LOADDEV(CmdCopyImageToBuffer);
    LOADDEV(QueueSubmit);
    LOADDEV(CreateFence);
    LOADDEV(DestroyFence);
    LOADDEV(WaitForFences);
    LOADDEV(CreateSemaphore);
    LOADDEV(DestroySemaphore);
    LOADDEV(CreateImage);
    LOADDEV(DestroyImage);
    LOADDEV(GetImageMemoryRequirements);
    LOADDEV(BindImageMemory);
    LOADDEV(ResetFences);
    LOADDEV(AcquireNextImageKHR);
    LOADDEV(AcquireNextImage2KHR);
    pthread_mutex_init(&d->xq_lock, NULL);
    if (extra && d->GetDeviceQueue) {
        d->GetDeviceQueue(*out, xfamily, xindex, &d->xq);
        if (d->xq)
            *(void **)d->xq = *(void **)*out; /* the loader's dispatch, as for the command buffer of take_picture */
    }
    VkPhysicalDeviceProperties props;
    inst->GetPhysicalDeviceProperties(phys, &props);
    snprintf(d->name, sizeof d->name, "%s", props.deviceName);
    pthread_mutex_lock(&lock);
    d->next = devs;
    devs = d;
    pthread_mutex_unlock(&lock);
    if (!twb.renderer[0])
        snprintf(twb.renderer, sizeof twb.renderer, "%s", d->name);
    twb_log("layer on device %s", d->name);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL hook_DestroyDevice(VkDevice device, const VkAllocationCallbacks *ac)
{
    dev_t_ *d = dev_by_key(key_of(device));
    if (!d)
        return;
    PFN_vkDestroyDevice destroy = d->DestroyDevice;
    pthread_mutex_lock(&lock);
    for (dev_t_ **p = &devs; *p; p = &(*p)->next)
        if (*p == d) {
            *p = d->next;
            break;
        }
    pthread_mutex_unlock(&lock);
    while (d->swaps) {
        swap_t *s = d->swaps;
        d->swaps = s->next;
        free(s);
    }
    free(d);
    destroy(device, ac);
}

static VKAPI_ATTR void VKAPI_CALL hook_GetDeviceQueue(VkDevice device, uint32_t family, uint32_t index, VkQueue *q)
{
    dev_t_ *d = dev_by_key(key_of(device));
    d->GetDeviceQueue(device, family, index, q);
    if (*q && d->nqueues < 32) {
        d->queues[d->nqueues].q = *q;
        d->queues[d->nqueues].family = family;
        d->nqueues++;
    }
}

static VKAPI_ATTR void VKAPI_CALL hook_GetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2 *info, VkQueue *q)
{
    dev_t_ *d = dev_by_key(key_of(device));
    d->GetDeviceQueue2(device, info, q);
    if (*q && d->nqueues < 32) {
        d->queues[d->nqueues].q = *q;
        d->queues[d->nqueues].family = info->queueFamilyIndex;
        d->nqueues++;
    }
}

/* ---- fake_wsi: swapchains of the layer's own ---- */

static swap_t *swap_of(dev_t_ *d, VkSwapchainKHR h)
{
    pthread_mutex_lock(&lock);
    swap_t *s = d->swaps;
    while (s && s->handle != h)
        s = s->next;
    pthread_mutex_unlock(&lock);
    return s;
}

static VkQueue fake_queue(dev_t_ *d)
{
    return d->xq ? d->xq : (d->nqueues ? d->queues[0].q : VK_NULL_HANDLE);
}

/* An (almost) empty submission on the layer's queue: waits `wait`, signals `signal` and `fence`. */
static VkResult fake_submit(dev_t_ *d, VkQueue fallback, uint32_t nwait, const VkSemaphore *wait, VkSemaphore signal, VkFence fence)
{
    VkQueue q = fake_queue(d);
    if (!q)
        q = fallback;
    if (!q)
        return VK_ERROR_DEVICE_LOST;
    VkPipelineStageFlags stages[64];
    if (nwait > 64)
        nwait = 64;
    for (uint32_t k = 0; k < nwait; k++)
        stages[k] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .waitSemaphoreCount = nwait, .pWaitSemaphores = wait, .pWaitDstStageMask = stages,
                       .signalSemaphoreCount = signal ? 1 : 0, .pSignalSemaphores = &signal};
    pthread_mutex_lock(&d->xq_lock);
    VkResult r = d->QueueSubmit(q, 1, &si, fence);
    pthread_mutex_unlock(&d->xq_lock);
    return r;
}

static void fake_free_swapchain(dev_t_ *d, swap_t *s)
{
    for (uint32_t k = 0; k < s->count; k++) {
        if (s->pending[k] && s->done[k])
            d->WaitForFences(d->handle, 1, &s->done[k], VK_TRUE, 10ull * 1000000000ull);
        if (s->done[k])
            d->DestroyFence(d->handle, s->done[k], NULL);
        if (s->images[k])
            d->DestroyImage(d->handle, s->images[k], NULL);
        if (s->memory[k])
            d->FreeMemory(d->handle, s->memory[k], NULL);
    }
    free(s);
}

static VkResult fake_create_swapchain(dev_t_ *d, VkDevice device, const VkSwapchainCreateInfoKHR *ci, VkSwapchainKHR *out)
{
    uint32_t n = ci->minImageCount < 3 ? 3 : ci->minImageCount;
    if (n > 16)
        n = 16;
    swap_t *s = calloc(1, sizeof *s);
    if (!s)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    s->fake = 1;
    s->handle = (VkSwapchainKHR)s;
    s->format = ci->imageFormat;
    s->extent = ci->imageExtent;
    s->can_copy = 1;
    VkImageFormatListCreateInfo formats;
    VkImageCreateInfo ic = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = ci->imageFormat,
                            .extent = {ci->imageExtent.width, ci->imageExtent.height, 1}, .mipLevels = 1,
                            .arrayLayers = ci->imageArrayLayers ? ci->imageArrayLayers : 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = ci->imageUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            .sharingMode = ci->imageSharingMode, .queueFamilyIndexCount = ci->queueFamilyIndexCount,
                            .pQueueFamilyIndices = ci->pQueueFamilyIndices, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    if (ci->flags & VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR)
        ic.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    for (const VkBaseInStructure *b = ci->pNext; b; b = b->pNext)
        if (b->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
            formats = *(const VkImageFormatListCreateInfo *)b;
            formats.pNext = NULL;
            ic.pNext = &formats;
        }
    VkPhysicalDeviceMemoryProperties mp;
    d->inst->GetPhysicalDeviceMemoryProperties(d->phys, &mp);
    VkResult r = VK_SUCCESS;
    for (uint32_t k = 0; k < n && r == VK_SUCCESS; k++) {
        VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        r = d->CreateImage(device, &ic, NULL, &s->images[k]);
        if (r != VK_SUCCESS)
            break;
        s->count = k + 1;
        VkMemoryRequirements mr;
        d->GetImageMemoryRequirements(device, s->images[k], &mr);
        uint32_t type = UINT32_MAX;
        for (uint32_t t = 0; t < mp.memoryTypeCount && type == UINT32_MAX; t++)
            if ((mr.memoryTypeBits & (1u << t)) && (mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                type = t;
        for (uint32_t t = 0; t < mp.memoryTypeCount && type == UINT32_MAX; t++)
            if (mr.memoryTypeBits & (1u << t))
                type = t;
        VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = type};
        if (type == UINT32_MAX)
            r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
        else if ((r = d->AllocateMemory(device, &mai, NULL, &s->memory[k])) == VK_SUCCESS &&
                 (r = d->BindImageMemory(device, s->images[k], s->memory[k], 0)) == VK_SUCCESS)
            r = d->CreateFence(device, &fci, NULL, &s->done[k]);
    }
    if (r != VK_SUCCESS) {
        twb_log("swapchain of the layer's own: image creation failed (%d)", r);
        fake_free_swapchain(d, s);
        return r;
    }
    *out = s->handle;
    pthread_mutex_lock(&lock);
    s->next = d->swaps;
    d->swaps = s;
    pthread_mutex_unlock(&lock);
    twb_log("swapchain of the layer's own %ux%u format %d images %u", s->extent.width, s->extent.height, s->format, s->count);
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_GetSwapchainImages(VkDevice device, VkSwapchainKHR sc, uint32_t *count, VkImage *images)
{
    dev_t_ *d = dev_by_key(key_of(device));
    swap_t *s = swap_of(d, sc);
    if (!s || !s->fake)
        return d->GetSwapchainImagesKHR(device, sc, count, images);
    if (!images) {
        *count = s->count;
        return VK_SUCCESS;
    }
    uint32_t c = *count < s->count ? *count : s->count;
    memcpy(images, s->images, c * sizeof *images);
    *count = c;
    return c < s->count ? VK_INCOMPLETE : VK_SUCCESS;
}

/* The next image nobody holds, once the work that presented it last has finished (a real swapchain throttles the same way). */
static VkResult fake_acquire(dev_t_ *d, VkDevice device, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem, VkFence fence, uint32_t *index)
{
    swap_t *s = swap_of(d, sc);
    if (!s || !s->fake)
        return VK_ERROR_SURFACE_LOST_KHR;
    uint32_t k = UINT32_MAX;
    int pending = 0;
    pthread_mutex_lock(&lock);
    for (uint32_t t = 0; t < s->count; t++) {
        uint32_t c = (s->ring + t) % s->count;
        if (!s->acquired[c]) {
            k = c;
            break;
        }
    }
    if (k != UINT32_MAX) {
        s->acquired[k] = 1;
        pending = s->pending[k];
        s->pending[k] = 0;
        s->ring = (k + 1) % s->count;
    }
    pthread_mutex_unlock(&lock);
    if (k == UINT32_MAX)
        return timeout ? VK_TIMEOUT : VK_NOT_READY;
    if (pending)
        d->WaitForFences(device, 1, &s->done[k], VK_TRUE, 10ull * 1000000000ull);
    if (sem || fence) {
        VkResult r = fake_submit(d, VK_NULL_HANDLE, 0, NULL, sem, fence);
        if (r != VK_SUCCESS)
            return r;
    }
    *index = k;
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_AcquireNextImage(VkDevice device, VkSwapchainKHR sc, uint64_t timeout, VkSemaphore sem, VkFence fence, uint32_t *index)
{
    dev_t_ *d = dev_by_key(key_of(device));
    return fake_acquire(d, device, sc, timeout, sem, fence, index);
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_AcquireNextImage2(VkDevice device, const VkAcquireNextImageInfoKHR *info, uint32_t *index)
{
    dev_t_ *d = dev_by_key(key_of(device));
    return fake_acquire(d, device, info->swapchain, info->timeout, info->semaphore, info->fence, index);
}

#ifdef VK_EXT_swapchain_maintenance1
static VKAPI_ATTR VkResult VKAPI_CALL hook_ReleaseSwapchainImages(VkDevice device, const VkReleaseSwapchainImagesInfoEXT *info)
{
    dev_t_ *d = dev_by_key(key_of(device));
    swap_t *s = swap_of(d, info->swapchain);
    if (s && s->fake) {
        pthread_mutex_lock(&lock);
        for (uint32_t k = 0; k < info->imageIndexCount; k++)
            if (info->pImageIndices[k] < s->count)
                s->acquired[info->pImageIndices[k]] = 0;
        pthread_mutex_unlock(&lock);
    }
    return VK_SUCCESS;
}
#endif

static VKAPI_ATTR VkResult VKAPI_CALL hook_CreateSwapchain(VkDevice device, const VkSwapchainCreateInfoKHR *ci, const VkAllocationCallbacks *ac, VkSwapchainKHR *out)
{
    dev_t_ *d = dev_by_key(key_of(device));
    if (fake_wsi)
        return fake_create_swapchain(d, device, ci, out);
    VkSwapchainCreateInfoKHR c = *ci;
    int can_copy = 0;
    VkSurfaceCapabilitiesKHR caps;
    if (d->inst->GetSurfaceCaps && d->inst->GetSurfaceCaps(d->phys, ci->surface, &caps) == VK_SUCCESS &&
        (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT)) {
        c.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        can_copy = 1;
    }
    if (force_mode != (VkPresentModeKHR)-1 && d->inst->GetPresentModes) {
        uint32_t n = 0;
        VkPresentModeKHR modes[16];
        d->inst->GetPresentModes(d->phys, ci->surface, &n, NULL);
        if (n > 16)
            n = 16;
        d->inst->GetPresentModes(d->phys, ci->surface, &n, modes);
        for (uint32_t k = 0; k < n; k++)
            if (modes[k] == force_mode)
                c.presentMode = force_mode;
    }
    VkResult r = d->CreateSwapchainKHR(device, &c, ac, out);
    if (r != VK_SUCCESS)
        return r;
    swap_t *s = calloc(1, sizeof *s);
    s->handle = *out;
    s->format = ci->imageFormat;
    s->extent = ci->imageExtent;
    s->can_copy = can_copy;
    uint32_t n = 0;
    d->GetSwapchainImagesKHR(device, *out, &n, NULL);
    if (n > 16)
        n = 16;
    s->count = n;
    d->GetSwapchainImagesKHR(device, *out, &n, s->images);
    pthread_mutex_lock(&lock);
    s->next = d->swaps;
    d->swaps = s;
    pthread_mutex_unlock(&lock);
    twb_log("swapchain %ux%u format %d images %u present mode %d copy=%d", s->extent.width, s->extent.height, s->format, n, c.presentMode,
            can_copy);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL hook_DestroySwapchain(VkDevice device, VkSwapchainKHR sc, const VkAllocationCallbacks *ac)
{
    dev_t_ *d = dev_by_key(key_of(device));
    swap_t *gone = NULL;
    pthread_mutex_lock(&lock);
    for (swap_t **p = &d->swaps; *p; p = &(*p)->next)
        if ((*p)->handle == sc) {
            gone = *p;
            *p = gone->next;
            break;
        }
    pthread_mutex_unlock(&lock);
    if (gone && gone->fake) {
        fake_free_swapchain(d, gone);
        return;
    }
    free(gone);
    d->DestroySwapchainKHR(device, sc, ac);
}

/* Copies image `index` of `s` to the host while it is in PRESENT_SRC; the present then waits on `*sem_out`.
 * Returns 1 when the picture was taken. */
static int take_picture(dev_t_ *d, VkQueue queue, swap_t *s, uint32_t index, const VkPresentInfoKHR *pi, VkSemaphore *sem_out)
{
    if (!s->can_copy || index >= s->count)
        return 0;
    int bgra = s->format == VK_FORMAT_B8G8R8A8_UNORM || s->format == VK_FORMAT_B8G8R8A8_SRGB;
    int rgba = s->format == VK_FORMAT_R8G8B8A8_UNORM || s->format == VK_FORMAT_R8G8B8A8_SRGB;
    if (!bgra && !rgba) {
        twb_log("picture: swapchain format %d is not an 8-bit RGBA / BGRA one", s->format);
        twb.shot_done = 1;
        return 0;
    }
    uint32_t family = 0;
    for (int k = 0; k < d->nqueues; k++)
        if (d->queues[k].q == queue)
            family = d->queues[k].family;
    uint32_t w = s->extent.width, h = s->extent.height;
    VkDeviceSize size = (VkDeviceSize)w * h * 4;

    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkSemaphore sem = VK_NULL_HANDLE;
    int ok = 0;

    VkBufferCreateInfo bci = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                              .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    if (d->CreateBuffer(d->handle, &bci, NULL, &buf) != VK_SUCCESS)
        goto out;
    VkMemoryRequirements mr;
    d->GetBufferMemoryRequirements(d->handle, buf, &mr);
    VkPhysicalDeviceMemoryProperties mp;
    d->inst->GetPhysicalDeviceMemoryProperties(d->phys, &mp);
    uint32_t type = UINT32_MAX;
    for (uint32_t k = 0; k < mp.memoryTypeCount; k++) {
        VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if ((mr.memoryTypeBits & (1u << k)) && (mp.memoryTypes[k].propertyFlags & want) == want) {
            type = k;
            break;
        }
    }
    if (type == UINT32_MAX)
        goto out;
    VkMemoryAllocateInfo mai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = type};
    if (d->AllocateMemory(d->handle, &mai, NULL, &mem) != VK_SUCCESS || d->BindBufferMemory(d->handle, buf, mem, 0) != VK_SUCCESS)
        goto out;
    VkCommandPoolCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family};
    if (d->CreateCommandPool(d->handle, &pci, NULL, &pool) != VK_SUCCESS)
        goto out;
    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo cai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
                                       .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    if (d->AllocateCommandBuffers(d->handle, &cai, &cb) != VK_SUCCESS)
        goto out;
    /* the loader gives dispatchable handles their dispatch table when the layer creates them through the device */
    *(void **)cb = *(void **)d->handle;
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    d->BeginCommandBuffer(cb, &bi);
    VkImageMemoryBarrier to = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT,
                               .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT, .oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                               .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = s->images[index],
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &to);
    VkBufferImageCopy region = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {w, h, 1}};
    d->CmdCopyImageToBuffer(cb, s->images[index], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &region);
    VkImageMemoryBarrier back = to;
    back.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    back.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    back.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    back.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    d->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &back);
    d->EndCommandBuffer(cb);

    VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkSemaphoreCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    d->CreateFence(d->handle, &fci, NULL, &fence);
    d->CreateSemaphore(d->handle, &sci, NULL, &sem);
    VkPipelineStageFlags stages[64];
    uint32_t nwait = pi->waitSemaphoreCount > 64 ? 64 : pi->waitSemaphoreCount;
    for (uint32_t k = 0; k < nwait; k++)
        stages[k] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .waitSemaphoreCount = nwait, .pWaitSemaphores = pi->pWaitSemaphores,
                       .pWaitDstStageMask = stages, .commandBufferCount = 1, .pCommandBuffers = &cb, .signalSemaphoreCount = 1,
                       .pSignalSemaphores = &sem};
    if (d->QueueSubmit(queue, 1, &si, fence) != VK_SUCCESS)
        goto out;
    d->WaitForFences(d->handle, 1, &fence, VK_TRUE, 10ull * 1000000000ull);
    void *p = NULL;
    if (d->MapMemory(d->handle, mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS)
        goto out;
    const uint8_t *src = p;
    uint8_t *rgb = malloc((size_t)w * h * 3);
    for (size_t k = 0; k < (size_t)w * h; k++) {
        rgb[3 * k] = src[4 * k + (bgra ? 2 : 0)];
        rgb[3 * k + 1] = src[4 * k + 1];
        rgb[3 * k + 2] = src[4 * k + (bgra ? 0 : 2)];
    }
    d->UnmapMemory(d->handle, mem);
    twb_save_ppm(rgb, (int)w, (int)h);
    free(rgb);
    ok = 1;
out:
    if (fence)
        d->DestroyFence(d->handle, fence, NULL);
    if (pool)
        d->DestroyCommandPool(d->handle, pool, NULL);
    if (buf)
        d->DestroyBuffer(d->handle, buf, NULL);
    if (mem)
        d->FreeMemory(d->handle, mem, NULL);
    if (ok) {
        *sem_out = sem; /* destroyed with the device: one per picture */
    } else if (sem) {
        d->DestroySemaphore(d->handle, sem, NULL);
    }
    return ok;
}

static dev_t_ *present_dev;

static void vk_idle(void)
{
    if (present_dev && present_dev->DeviceWaitIdle)
        present_dev->DeviceWaitIdle(present_dev->handle);
}

/* fake_wsi: nothing is shown. The application's semaphores are waited on the layer's queue, whose fence tells vkAcquireNextImageKHR when the
 * image is free again; the picture (TWB_SHOT) is taken first, on the presenting queue, as for a driver's swapchain. */
static VkResult fake_present(dev_t_ *d, VkQueue queue, const VkPresentInfoKHR *pi)
{
    uint32_t nwait = pi->waitSemaphoreCount;
    const VkSemaphore *wait = pi->pWaitSemaphores;
    VkSemaphore picture = VK_NULL_HANDLE;
    if (twb.inited && twb_shot_due() && pi->swapchainCount > 0) {
        swap_t *s = swap_of(d, pi->pSwapchains[0]);
        if (s && take_picture(d, queue, s, pi->pImageIndices[0], pi, &picture)) {
            nwait = 1;
            wait = &picture;
        } else {
            twb.shot_done = 1;
        }
    }
#ifdef VK_EXT_swapchain_maintenance1
    const VkSwapchainPresentFenceInfoEXT *pf = NULL;
    for (const VkBaseInStructure *b = pi->pNext; b; b = b->pNext)
        if (b->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT)
            pf = (const VkSwapchainPresentFenceInfoEXT *)b;
#endif
    VkResult result = VK_SUCCESS;
    for (uint32_t k = 0; k < pi->swapchainCount; k++) {
        swap_t *s = swap_of(d, pi->pSwapchains[k]);
        uint32_t index = pi->pImageIndices[k];
        VkResult r = VK_SUCCESS;
        if (!s || !s->fake || index >= s->count) {
            r = VK_ERROR_OUT_OF_DATE_KHR;
        } else {
            d->ResetFences(d->handle, 1, &s->done[index]);
            r = fake_submit(d, queue, k == 0 ? nwait : 0, k == 0 ? wait : NULL, VK_NULL_HANDLE, s->done[index]);
            pthread_mutex_lock(&lock);
            s->acquired[index] = 0;
            s->pending[index] = r == VK_SUCCESS;
            pthread_mutex_unlock(&lock);
#ifdef VK_EXT_swapchain_maintenance1
            if (pf && k < pf->swapchainCount && pf->pFences[k])
                fake_submit(d, queue, 0, NULL, VK_NULL_HANDLE, pf->pFences[k]);
#endif
        }
        if (pi->pResults)
            pi->pResults[k] = r;
        if (r != VK_SUCCESS && result == VK_SUCCESS)
            result = r;
    }
    twb_frame_done();
    return result;
}

static VKAPI_ATTR VkResult VKAPI_CALL hook_QueuePresent(VkQueue queue, const VkPresentInfoKHR *pi)
{
    /* queues are dispatchable: their dispatch key is the device's */
    dev_t_ *d = dev_by_key(key_of(queue));
    present_dev = d;
    twb_sync = vk_idle;
    if (fake_wsi)
        return fake_present(d, queue, pi);
    VkResult r;
    if (twb.inited && twb_shot_due() && pi->swapchainCount > 0) {
        swap_t *s = NULL;
        pthread_mutex_lock(&lock);
        for (swap_t *x = d->swaps; x; x = x->next)
            if (x->handle == pi->pSwapchains[0])
                s = x;
        pthread_mutex_unlock(&lock);
        VkSemaphore sem = VK_NULL_HANDLE;
        if (s && take_picture(d, queue, s, pi->pImageIndices[0], pi, &sem)) {
            VkPresentInfoKHR p2 = *pi;
            p2.waitSemaphoreCount = 1;
            p2.pWaitSemaphores = &sem;
            r = d->QueuePresentKHR(queue, &p2);
            twb_frame_done();
            return r;
        }
        twb.shot_done = 1;
    }
    r = d->QueuePresentKHR(queue, pi);
    twb_frame_done();
    return r;
}

/* ---- dispatch ---- */

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hook_GetDeviceProcAddr(VkDevice device, const char *name)
{
#define H(n, f) if (!strcmp(name, "vk" n)) return (PFN_vkVoidFunction)f
    H("GetDeviceProcAddr", hook_GetDeviceProcAddr);
    H("DestroyDevice", hook_DestroyDevice);
    H("GetDeviceQueue", hook_GetDeviceQueue);
    H("GetDeviceQueue2", hook_GetDeviceQueue2);
    H("CreateSwapchainKHR", hook_CreateSwapchain);
    H("DestroySwapchainKHR", hook_DestroySwapchain);
    H("QueuePresentKHR", hook_QueuePresent);
    if (fake_wsi) {
        H("GetSwapchainImagesKHR", hook_GetSwapchainImages);
        H("AcquireNextImageKHR", hook_AcquireNextImage);
        H("AcquireNextImage2KHR", hook_AcquireNextImage2);
#ifdef VK_EXT_swapchain_maintenance1
        H("ReleaseSwapchainImagesEXT", hook_ReleaseSwapchainImages);
#endif
    }
    dev_t_ *d = dev_by_key(key_of(device));
    return d && d->gdpa ? d->gdpa(device, name) : NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL hook_GetInstanceProcAddr(VkInstance instance, const char *name)
{
    H("GetInstanceProcAddr", hook_GetInstanceProcAddr);
    H("CreateInstance", hook_CreateInstance);
    H("DestroyInstance", hook_DestroyInstance);
    H("CreateDevice", hook_CreateDevice);
    H("GetDeviceProcAddr", hook_GetDeviceProcAddr);
    H("DestroyDevice", hook_DestroyDevice);
    H("GetDeviceQueue", hook_GetDeviceQueue);
    H("GetDeviceQueue2", hook_GetDeviceQueue2);
    H("CreateSwapchainKHR", hook_CreateSwapchain);
    H("DestroySwapchainKHR", hook_DestroySwapchain);
    H("QueuePresentKHR", hook_QueuePresent);
    if (fake_wsi) {
        H("GetSwapchainImagesKHR", hook_GetSwapchainImages);
        H("AcquireNextImageKHR", hook_AcquireNextImage);
        H("AcquireNextImage2KHR", hook_AcquireNextImage2);
#ifdef VK_EXT_swapchain_maintenance1
        H("ReleaseSwapchainImagesEXT", hook_ReleaseSwapchainImages);
#endif
    }
    inst_t *i = instance ? inst_by_key(key_of(instance)) : NULL;
    if (i && fake_wsi) {
        H("CreateXcbSurfaceKHR", hook_FakeCreateSurface);
        H("CreateXlibSurfaceKHR", hook_FakeCreateSurface);
        H("CreateWaylandSurfaceKHR", hook_FakeCreateSurface);
        H("DestroySurfaceKHR", hook_FakeDestroySurface);
        H("GetPhysicalDeviceXcbPresentationSupportKHR", hook_PresentationSupport);
        H("GetPhysicalDeviceXlibPresentationSupportKHR", hook_PresentationSupport);
        H("GetPhysicalDeviceWaylandPresentationSupportKHR", hook_PresentationSupportWl);
        H("GetPhysicalDeviceSurfaceSupportKHR", hook_FakeSupport);
        H("GetPhysicalDeviceSurfaceCapabilitiesKHR", hook_FakeCaps);
        H("GetPhysicalDeviceSurfaceCapabilities2KHR", hook_FakeCaps2);
        H("GetPhysicalDeviceSurfaceFormatsKHR", hook_FakeFormats);
        H("GetPhysicalDeviceSurfaceFormats2KHR", hook_FakeFormats2);
        H("GetPhysicalDeviceSurfacePresentModesKHR", hook_FakeModes);
    } else if (i && headless) {
        H("CreateXcbSurfaceKHR", hook_CreateAnySurface);
        H("CreateXlibSurfaceKHR", hook_CreateAnySurface);
        H("CreateWaylandSurfaceKHR", hook_CreateAnySurface);
        H("GetPhysicalDeviceXcbPresentationSupportKHR", hook_PresentationSupport);
        H("GetPhysicalDeviceXlibPresentationSupportKHR", hook_PresentationSupport);
        H("GetPhysicalDeviceWaylandPresentationSupportKHR", hook_PresentationSupportWl);
        H("GetPhysicalDeviceSurfaceFormatsKHR", hook_GetSurfaceFormats);
        H("GetPhysicalDeviceSurfaceFormats2KHR", hook_GetSurfaceFormats2);
    }
    return i && i->gipa ? i->gipa(instance, name) : NULL;
}

EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v)
{
    if (v->loaderLayerInterfaceVersion < 2)
        return VK_ERROR_INITIALIZATION_FAILED;
    v->loaderLayerInterfaceVersion = 2;
    v->pfnGetInstanceProcAddr = hook_GetInstanceProcAddr;
    v->pfnGetDeviceProcAddr = hook_GetDeviceProcAddr;
    v->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}
