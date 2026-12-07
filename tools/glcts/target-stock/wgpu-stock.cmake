# dEQP target "wgpu-stock": glcts with the CTS's STANDARD EGL surfaceless / pbuffer platform (framework/platform/surfaceless),
# no twilight code in the binary. It links the system loader's libEGL.so.1 / libGLESv2.so.2 (resolved at run time to the
# Rust engine's libraries through LD_LIBRARY_PATH, or to the glvnd vendor selection via __EGL_VENDOR_LIBRARY_FILENAMES);
# GL (desktop) contexts are created through EGL_OPENGL_API + EGL_KHR_create_context and their entry points come from
# eglGetProcAddress. Same dependencies as the CTS's own targets/surfaceless (EGL + GLES2/3 headers and libraries; no pkg-config).
# Install by symlinking this directory to <VK-GL-CTS>/targets/wgpu-stock and configure with
# -DDEQP_TARGET=wgpu-stock -DGLES_ALLOW_DIRECT_LINK=ON (tools/glcts/build.sh --stock does both).
message("*** Using the stock EGL surfaceless target (for twilight's Rust libraries)")
set(DEQP_TARGET_NAME "twilight stock EGL")

set(DEQP_USE_SURFACELESS ON)
set(DEQP_SUPPORT_GLES2   ON)
set(DEQP_SUPPORT_GLES3   ON)
set(DEQP_SUPPORT_EGL     ON)

find_library(GLES2_LIBRARY NAMES GLESv2 libGLESv2)
find_library(EGL_LIBRARY NAMES EGL libEGL)
find_path(GLES2_INCLUDE_PATH GLES2/gl2.h)
find_path(GLES3_INCLUDE_PATH GLES3/gl3.h)
find_path(EGL_INCLUDE_PATH EGL/egl.h)

if (NOT GLES2_LIBRARY OR NOT GLES2_INCLUDE_PATH OR NOT GLES3_INCLUDE_PATH)
	message(FATAL_ERROR "GLESv2 library / GLES2 / GLES3 headers not found")
endif ()
if (NOT EGL_LIBRARY OR NOT EGL_INCLUDE_PATH)
	message(FATAL_ERROR "EGL library / headers not found")
endif ()

# GLESv2 provides the ES3 entry points as well.
set(DEQP_GLES2_LIBRARIES ${GLES2_LIBRARY})
set(DEQP_GLES3_LIBRARIES ${GLES2_LIBRARY})
set(DEQP_EGL_LIBRARIES ${EGL_LIBRARY})

include_directories(${GLES2_INCLUDE_PATH} ${GLES3_INCLUDE_PATH} ${EGL_INCLUDE_PATH})
set(DEQP_PLATFORM_LIBRARIES ${GLES2_LIBRARY} ${EGL_LIBRARY} ${CMAKE_DL_LIBS})
