/*
 * A glTF viewer on Filament, after Filament's samples/gltf_viewer.cpp: a PBR model lit by an image-based light (a
 * cmgen KTX pair: prefiltered reflections + spherical harmonics, and the skybox), a sun with shadows on a ground
 * plane, an orbit camera (camutils::Manipulator), and the View's post-processing (SSAO, bloom, TAA, SSR, FXAA).
 *
 * It runs on Filament's Vulkan backend over Twilight: the page calls these exports from requestAnimationFrame; the
 * engine is single-threaded (Filament's web configuration: UTILS_HAS_THREADING is 0 under Emscripten), so the driver
 * runs inside fv_frame, and its vk* calls that wait for the GPU suspend the module through JSPI.
 *
 * Licensed under the Apache License, Version 2.0, as Filament.
 */
#include "VulkanPlatformTwilight.h"

#include <filament/Camera.h>
#include <filament/ColorGrading.h>
#include <filament/Engine.h>
#include <filament/IndexBuffer.h>
#include <filament/IndirectLight.h>
#include <filament/LightManager.h>
#include <filament/Material.h>
#include <filament/MaterialInstance.h>
#include <filament/RenderableManager.h>
#include <filament/Renderer.h>
#include <filament/Scene.h>
#include <filament/Skybox.h>
#include <filament/SwapChain.h>
#include <filament/Texture.h>
#include <filament/ToneMapper.h>
#include <filament/TransformManager.h>
#include <filament/VertexBuffer.h>
#include <filament/View.h>
#include <filament/Viewport.h>

#include <gltfio/Animator.h>
#include <gltfio/AssetLoader.h>
#include <gltfio/FilamentAsset.h>
#include <gltfio/MaterialProvider.h>
#include <gltfio/ResourceLoader.h>
#include <gltfio/TextureProvider.h>

#include <camutils/Manipulator.h>

#include <image/Ktx1Bundle.h>
#include <ktxreader/Ktx1Reader.h>

#include <utils/EntityManager.h>
#include <utils/Log.h>

#include <math/mat4.h>
#include <math/norm.h>
#include <math/vec3.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#define EXPORT(name) extern "C" __attribute__((export_name(name)))

using namespace filament;
using namespace filament::math;
using namespace filament::gltfio;
using utils::Entity;
using utils::EntityManager;
using Manipulator = filament::camutils::Manipulator<float>;

namespace {

struct Viewer {
    twilight::VulkanPlatformTwilight platform;
    Engine* engine = nullptr;
    SwapChain* swapChain = nullptr;
    Renderer* renderer = nullptr;
    Scene* scene = nullptr;
    View* view = nullptr;
    Camera* camera = nullptr;
    Entity cameraEntity;
    Entity sun;
    ColorGrading* colorGrading = nullptr;

    MaterialProvider* materials = nullptr;
    AssetLoader* loader = nullptr;
    ResourceLoader* resources = nullptr;
    TextureProvider* stb = nullptr;
    FilamentAsset* asset = nullptr;
    bool loading = false;

    Texture* iblTexture = nullptr;
    Texture* skyTexture = nullptr;
    IndirectLight* indirectLight = nullptr;
    Skybox* skybox = nullptr;
    float iblIntensity = 30000.0f;
    bool showSkybox = true;

    Material* groundMaterial = nullptr;
    MaterialInstance* groundInstance = nullptr;
    VertexBuffer* groundVertices = nullptr;
    IndexBuffer* groundIndices = nullptr;
    Entity ground;
    bool showGround = true;

    Manipulator* manipulator = nullptr;
    int width = 1, height = 1;
    float spin = 0.0f;        // radians per second of the model about +Y
    float angle = 0.0f;
    double lastTime = -1.0;
    mat4f fit;                // the model's transform into a unit cube resting on the ground
    float groundY = -1.0f;
    float sunIntensity = 100000.0f;
    bool shadows = true;
};

Viewer* g = nullptr;

mat4f fitIntoUnitCube(Aabb const& bounds) {
    float3 const extent = bounds.max - bounds.min;
    float const maxExtent = std::max(extent.x, std::max(extent.y, extent.z));
    float const scale = maxExtent > 0.0f ? 2.0f / maxExtent : 1.0f;
    float3 const center = (bounds.min + bounds.max) * 0.5f;
    return mat4f::scaling(float3(scale)) * mat4f::translation(-center);
}

void createGround() {
    Viewer& v = *g;
    float const s = 12.0f;
    static float3 const vertices[4] = { { -s, 0, -s }, { -s, 0, s }, { s, 0, s }, { s, 0, -s } };
    // Tangent frame for +Y normals (unlit shadow-catcher: the normal still feeds the shadow bias).
    static short4 tbn[4];
    short4 const q = packSnorm16(
            mat3f::packTangentFrame(mat3f{ float3{ 1, 0, 0 }, float3{ 0, 0, -1 }, float3{ 0, 1, 0 } }).xyzw);
    for (auto& t : tbn) t = q;
    static uint16_t const indices[6] = { 0, 1, 2, 2, 3, 0 };
    v.groundVertices = VertexBuffer::Builder()
            .vertexCount(4)
            .bufferCount(2)
            .attribute(VertexAttribute::POSITION, 0, VertexBuffer::AttributeType::FLOAT3)
            .attribute(VertexAttribute::TANGENTS, 1, VertexBuffer::AttributeType::SHORT4)
            .normalized(VertexAttribute::TANGENTS)
            .build(*v.engine);
    v.groundVertices->setBufferAt(*v.engine, 0, VertexBuffer::BufferDescriptor(vertices, sizeof(vertices)));
    v.groundVertices->setBufferAt(*v.engine, 1, VertexBuffer::BufferDescriptor(tbn, sizeof(tbn)));
    v.groundIndices = IndexBuffer::Builder().indexCount(6).bufferType(IndexBuffer::IndexType::USHORT).build(*v.engine);
    v.groundIndices->setBuffer(*v.engine, IndexBuffer::BufferDescriptor(indices, sizeof(indices)));
    v.groundInstance = v.groundMaterial->createInstance();
    v.ground = EntityManager::get().create();
    RenderableManager::Builder(1)
            .boundingBox({ { -s, -0.01f, -s }, { s, 0.01f, s } })
            .material(0, v.groundInstance)
            .geometry(0, RenderableManager::PrimitiveType::TRIANGLES, v.groundVertices, v.groundIndices, 0, 6)
            .culling(false)
            .receiveShadows(true)
            .castShadows(false)
            .build(*v.engine, v.ground);
    v.scene->addEntity(v.ground);
}

void placeGround() {
    auto& tcm = g->engine->getTransformManager();
    tcm.setTransform(tcm.getInstance(g->ground), mat4f::translation(float3{ 0, g->groundY, 0 }));
}

void updateModelTransform() {
    if (!g->asset) return;
    auto& tcm = g->engine->getTransformManager();
    mat4f const spin = mat4f::rotation(g->angle, float3{ 0, 1, 0 });
    tcm.setTransform(tcm.getInstance(g->asset->getRoot()), spin * g->fit);
}

void applyView() {
    View& view = *g->view;
    view.setShadowingEnabled(g->shadows);
    g->engine->getLightManager().setShadowCaster(g->engine->getLightManager().getInstance(g->sun), g->shadows);
}

void updateProjection() {
    float const aspect = float(g->width) / float(std::max(1, g->height));
    g->camera->setLensProjection(28.0f, aspect, 0.05f, 100.0f);
    g->view->setViewport({ 0, 0, uint32_t(g->width), uint32_t(g->height) });
    g->manipulator->setViewport(g->width, g->height);
}

} // namespace

// Memory for the page's data (models, KTX, the ubershader archive), from the module's allocator.
EXPORT("fv_malloc") void* fv_malloc(size_t size) { return malloc(size); }
EXPORT("fv_free") void fv_free(void* p) { free(p); }

/**
 * Starts the engine on the canvas (handle 1) at width x height. `uber` is gltfio's ubershader archive (uberz), `ground`
 * the compiled ground material (filamat); both compiled by matc for Vulkan (SPIR-V). Returns 0 on success.
 */
EXPORT("fv_init") int fv_init(int width, int height, void const* uber, size_t uberSize, void const* ground,
        size_t groundSize) {
    g = new Viewer();
    Viewer& v = *g;
    v.width = width;
    v.height = height;
    v.engine = Engine::Builder()
            .backend(Engine::Backend::VULKAN)
            .platform(&v.platform)
            .build();
    if (!v.engine) return 1;
    v.swapChain = v.engine->createSwapChain((void*) uintptr_t(1));
    if (!v.swapChain) return 2;
    v.renderer = v.engine->createRenderer();
    v.renderer->setClearOptions({ .clearColor = { 0.04f, 0.04f, 0.05f, 1.0f }, .clear = true });
    v.scene = v.engine->createScene();
    v.view = v.engine->createView();
    v.cameraEntity = EntityManager::get().create();
    v.camera = v.engine->createCamera(v.cameraEntity);
    v.camera->setExposure(16.0f, 1.0f / 125.0f, 100.0f);
    v.view->setScene(v.scene);
    v.view->setCamera(v.camera);

    // Post-processing defaults: what gltf_viewer turns on for a good-looking frame.
    static AgxToneMapper agx;
    v.colorGrading = ColorGrading::Builder().toneMapper(&agx).build(*v.engine);
    v.view->setColorGrading(v.colorGrading);
    v.view->setAntiAliasing(View::AntiAliasing::FXAA);
    v.view->setAmbientOcclusionOptions({ .radius = 0.3f, .intensity = 1.0f, .quality = View::QualityLevel::MEDIUM,
            .enabled = true });
    v.view->setBloomOptions({ .strength = 0.08f, .resolution = 384, .levels = 6, .enabled = true });
    v.view->setTemporalAntiAliasingOptions({ .enabled = true });
    v.view->setShadowType(View::ShadowType::PCF);
    v.view->setSoftShadowOptions({});

    v.sun = EntityManager::get().create();
    LightManager::Builder(LightManager::Type::SUN)
            .color(Color::toLinear<ACCURATE>(sRGBColor(0.98f, 0.92f, 0.89f)))
            .intensity(v.sunIntensity)
            .direction(normalize(float3{ 0.6f, -1.0f, -0.8f }))
            .sunAngularRadius(1.9f)
            .castShadows(true)
            .shadowOptions({ .mapSize = 2048, .shadowCascades = 1 })
            .build(*v.engine, v.sun);
    v.scene->addEntity(v.sun);

    v.manipulator = Manipulator::Builder()
            .targetPosition(0, 0, 0)
            .orbitHomePosition(0, 0.5f, 4.2f)
            .zoomSpeed(0.01f)
            .orbitSpeed(0.005f, 0.005f)
            .viewport(width, height)
            .build(camutils::Mode::ORBIT);

    v.materials = createUbershaderProvider(v.engine, uber, uberSize);
    v.loader = AssetLoader::create({ .engine = v.engine, .materials = v.materials });
    v.resources = new ResourceLoader({ .engine = v.engine, .normalizeSkinningWeights = true });
    v.stb = createStbProvider(v.engine);
    v.resources->addTextureProvider("image/png", v.stb);
    v.resources->addTextureProvider("image/jpeg", v.stb);

    v.groundMaterial = Material::Builder().package(ground, groundSize).build(*v.engine);
    createGround();
    placeGround();
    applyView();
    updateProjection();
    return 0;
}

/** Replaces the model with the glTF binary (.glb) at data. Its textures decode over the next frames. 0 on success. */
EXPORT("fv_load_model") int fv_load_model(void const* data, size_t size) {
    Viewer& v = *g;
    if (v.asset) {
        v.scene->removeEntities(v.asset->getEntities(), v.asset->getEntityCount());
        v.resources->evictResourceData();
        v.loader->destroyAsset(v.asset);
        v.asset = nullptr;
    }
    v.asset = v.loader->createAsset((uint8_t const*) data, uint32_t(size));
    if (!v.asset) return 1;
    if (!v.resources->asyncBeginLoad(v.asset)) return 2;
    v.loading = true;

    Aabb const bounds = v.asset->getBoundingBox();
    v.fit = fitIntoUnitCube(bounds);
    v.groundY = (v.fit * float4(bounds.min, 1.0f)).y;
    v.angle = 0.0f;
    placeGround();
    updateModelTransform();
    v.scene->addEntities(v.asset->getEntities(), v.asset->getEntityCount());
    return 0;
}

/** How far the model's resources are loaded, 0 to 1. */
EXPORT("fv_load_progress") float fv_load_progress() {
    return g && g->asset ? (g->loading ? g->resources->asyncGetLoadProgress() : 1.0f) : 0.0f;
}

/** Replaces the image-based light: cmgen's <name>_ibl.ktx and <name>_skybox.ktx. 0 on success. */
EXPORT("fv_load_ibl") int fv_load_ibl(void const* ibl, size_t iblSize, void const* sky, size_t skySize) {
    Viewer& v = *g;
    auto* iblBundle = new image::Ktx1Bundle((uint8_t const*) ibl, uint32_t(iblSize));
    auto* skyBundle = new image::Ktx1Bundle((uint8_t const*) sky, uint32_t(skySize));
    float3 harmonics[9];
    if (!iblBundle->getSphericalHarmonics(harmonics)) return 1;
    Texture* iblTexture = ktxreader::Ktx1Reader::createTexture(v.engine, iblBundle, false);
    Texture* skyTexture = ktxreader::Ktx1Reader::createTexture(v.engine, skyBundle, false);
    if (!iblTexture || !skyTexture) return 2;
    IndirectLight* light = IndirectLight::Builder()
            .reflections(iblTexture)
            .irradiance(3, harmonics)
            .intensity(v.iblIntensity)
            .build(*v.engine);
    Skybox* skybox = Skybox::Builder().environment(skyTexture).showSun(false).build(*v.engine);
    v.scene->setIndirectLight(light);
    v.scene->setSkybox(v.showSkybox ? skybox : nullptr);
    if (v.indirectLight) v.engine->destroy(v.indirectLight);
    if (v.skybox) v.engine->destroy(v.skybox);
    if (v.iblTexture) v.engine->destroy(v.iblTexture);
    if (v.skyTexture) v.engine->destroy(v.skyTexture);
    v.indirectLight = light;
    v.skybox = skybox;
    v.iblTexture = iblTexture;
    v.skyTexture = skyTexture;

    // The sun follows the environment's brightest direction, as gltf_viewer's IBL does.
    float3 const direction = light->getDirectionEstimate();
    auto& lm = v.engine->getLightManager();
    lm.setDirection(lm.getInstance(v.sun), direction);
    return 0;
}

/** Renders a frame (time in seconds). Returns 1 when a frame was drawn, 0 when the renderer skipped it. */
EXPORT("fv_frame") int fv_frame(double time) {
    Viewer& v = *g;
    float const dt = v.lastTime < 0.0 ? 0.0f : float(time - v.lastTime);
    v.lastTime = time;
    if (v.loading) {
        v.resources->asyncUpdateLoad();
        if (v.resources->asyncGetLoadProgress() >= 1.0f) {
            v.loading = false;
            v.asset->releaseSourceData();
        }
    }
    if (v.spin != 0.0f) {
        v.angle += v.spin * dt;
        updateModelTransform();
    }
    if (v.asset) {
        Animator* animator = v.asset->getInstance()->getAnimator();
        if (animator && animator->getAnimationCount() > 0) {
            animator->applyAnimation(0, float(std::fmod(time, double(animator->getAnimationDuration(0)))));
            animator->updateBoneMatrices();
        }
    }
    float3 eye, target, up;
    v.manipulator->getLookAt(&eye, &target, &up);
    v.camera->lookAt(eye, target, up);

    int drawn = 0;
    if (v.renderer->beginFrame(v.swapChain)) {
        v.renderer->render(v.view);
        v.renderer->endFrame();
        drawn = 1;
    }
    v.engine->execute();
    return drawn;
}

/** The canvas's new drawing-buffer size (the swapchain follows by itself: out-of-date, then recreated). */
EXPORT("fv_resize") void fv_resize(int width, int height) {
    g->width = std::max(1, width);
    g->height = std::max(1, height);
    updateProjection();
}

/** Orbit camera: kind 0 grab (strafe: pan), 1 move, 2 release; y is from the top. */
EXPORT("fv_pointer") void fv_pointer(int kind, int x, int y, int strafe) {
    int const fy = g->height - y;  // the manipulator's y goes up
    if (kind == 0) g->manipulator->grabBegin(x, fy, strafe != 0);
    else if (kind == 1) g->manipulator->grabUpdate(x, fy);
    else g->manipulator->grabEnd();
}

EXPORT("fv_scroll") void fv_scroll(int x, int y, float delta) {
    g->manipulator->scroll(x, g->height - y, delta);
}

/** Features and settings: see OPTION_* in filament.ts. */
EXPORT("fv_set") void fv_set(int option, float value) {
    Viewer& v = *g;
    View& view = *v.view;
    bool const on = value != 0.0f;
    switch (option) {
        case 0: v.shadows = on; applyView(); break;
        case 1: { auto o = view.getAmbientOcclusionOptions(); o.enabled = on; view.setAmbientOcclusionOptions(o); break; }
        case 2: { auto o = view.getBloomOptions(); o.enabled = on; view.setBloomOptions(o); break; }
        case 3: { auto o = view.getTemporalAntiAliasingOptions(); o.enabled = on; view.setTemporalAntiAliasingOptions(o); break; }
        case 4: { auto o = view.getScreenSpaceReflectionsOptions(); o.enabled = on; view.setScreenSpaceReflectionsOptions(o); break; }
        case 5: view.setAntiAliasing(on ? View::AntiAliasing::FXAA : View::AntiAliasing::NONE); break;
        case 6:
            v.iblIntensity = value;
            if (v.indirectLight) v.indirectLight->setIntensity(value);
            break;
        case 7: {
            v.sunIntensity = value;
            auto& lm = v.engine->getLightManager();
            lm.setIntensity(lm.getInstance(v.sun), value);
            break;
        }
        case 8: v.spin = value; break;
        case 9:
            v.showSkybox = on;
            v.scene->setSkybox(on ? v.skybox : nullptr);
            break;
        case 10:
            v.showGround = on;
            if (on) v.scene->addEntity(v.ground); else v.scene->remove(v.ground);
            break;
        case 11: { auto o = view.getVignetteOptions(); o.enabled = on; view.setVignetteOptions(o); break; }
        case 12: v.manipulator->jumpToBookmark(v.manipulator->getHomeBookmark()); break;
        default: break;
    }
}

int main() { return 0; }
