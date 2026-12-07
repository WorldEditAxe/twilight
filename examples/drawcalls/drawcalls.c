/* A benchmark of OpenGL call overhead: programs that issue very many small GL calls and very high draw counts, so the
 * CPU cost per call of an OpenGL implementation shows. Built twice from one source, as examples/raytracer is (see the
 * Makefile): against the system's libEGL / libGL (Mesa), and against Twilight's libEGL.so.1 / libGL.so.1.
 *
 * Each test is a loop of N iterations, run R times after one warm-up round. A round times the loop of GL calls only
 * ("issue", CLOCK_MONOTONIC), then glFinish() on its own ("finish"), so the cost of a call and the GPU or driver drain
 * are not mixed. Every target is 64x64 RGBA8 and every draw is one 3-vertex triangle, so the GPU work per call is
 * negligible and the CPU cost of the calls dominates. README.md describes the tests.
 *
 *   drawcalls [-t test]... [-n iterations] [-r rounds] [-j] [--native-gpu-timestamps]
 *
 * -t selects tests by name (default: all), -n overrides every test's default N, -j prints one JSON object per test
 * (the context lines then go to stderr). A test that cannot run (a missing entry point, a shader that does not build,
 * a GL error) is printed as UNSUPPORTED and the others still run; the exit status is then 1.
 * --native-gpu-timestamps adds hardware timestamp intervals on the NVIDIA native driver only. These diagnostic
 * intervals include GPU timeline stalls; instrumented issue/wall figures are excluded from performance validation.
 */
#define _POSIX_C_SOURCE 200809L
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---- GL entry points ---------------------------------------------------------------------------------------- */

#define GL_FUNCS(X)                                                                                              \
	X(PFNGLGETSTRINGPROC, GetString)                                                                         \
	X(PFNGLGETINTEGERVPROC, GetIntegerv)                                                                     \
	X(PFNGLGETERRORPROC, GetError)                                                                           \
	X(PFNGLGENQUERIESPROC, GenQueries)                                                                       \
	X(PFNGLDELETEQUERIESPROC, DeleteQueries)                                                                 \
	X(PFNGLQUERYCOUNTERPROC, QueryCounter)                                                                   \
	X(PFNGLGETQUERYOBJECTUI64VPROC, GetQueryObjectui64v)                                                      \
	X(PFNGLFINISHPROC, Finish)                                                                               \
	X(PFNGLENABLEPROC, Enable)                                                                               \
	X(PFNGLDISABLEPROC, Disable)                                                                             \
	X(PFNGLVIEWPORTPROC, Viewport)                                                                           \
	X(PFNGLSCISSORPROC, Scissor)                                                                             \
	X(PFNGLBLENDFUNCPROC, BlendFunc)                                                                         \
	X(PFNGLBLENDCOLORPROC, BlendColor)                                                                       \
	X(PFNGLDEPTHMASKPROC, DepthMask)                                                                         \
	X(PFNGLDEPTHFUNCPROC, DepthFunc)                                                                         \
	X(PFNGLCOLORMASKPROC, ColorMask)                                                                         \
	X(PFNGLCLEARCOLORPROC, ClearColor)                                                                       \
	X(PFNGLCLEARPROC, Clear)                                                                                 \
	X(PFNGLCREATESHADERPROC, CreateShader)                                                                   \
	X(PFNGLSHADERSOURCEPROC, ShaderSource)                                                                   \
	X(PFNGLCOMPILESHADERPROC, CompileShader)                                                                 \
	X(PFNGLGETSHADERIVPROC, GetShaderiv)                                                                     \
	X(PFNGLGETSHADERINFOLOGPROC, GetShaderInfoLog)                                                           \
	X(PFNGLDELETESHADERPROC, DeleteShader)                                                                   \
	X(PFNGLCREATEPROGRAMPROC, CreateProgram)                                                                 \
	X(PFNGLATTACHSHADERPROC, AttachShader)                                                                   \
	X(PFNGLLINKPROGRAMPROC, LinkProgram)                                                                     \
	X(PFNGLGETPROGRAMIVPROC, GetProgramiv)                                                                   \
	X(PFNGLGETPROGRAMINFOLOGPROC, GetProgramInfoLog)                                                         \
	X(PFNGLUSEPROGRAMPROC, UseProgram)                                                                       \
	X(PFNGLDELETEPROGRAMPROC, DeleteProgram)                                                                 \
	X(PFNGLUNIFORM4FPROC, Uniform4f)                                                                         \
	X(PFNGLCREATEBUFFERSPROC, CreateBuffers)                                                                 \
	X(PFNGLNAMEDBUFFERSTORAGEPROC, NamedBufferStorage)                                                       \
	X(PFNGLNAMEDBUFFERSUBDATAPROC, NamedBufferSubData)                                                       \
	X(PFNGLGETNAMEDBUFFERSUBDATAPROC, GetNamedBufferSubData)                                                 \
	X(PFNGLMAPNAMEDBUFFERRANGEPROC, MapNamedBufferRange)                                                     \
	X(PFNGLUNMAPNAMEDBUFFERPROC, UnmapNamedBuffer)                                                           \
	X(PFNGLBINDBUFFERPROC, BindBuffer)                                                                       \
	X(PFNGLBINDBUFFERBASEPROC, BindBufferBase)                                                               \
	X(PFNGLDELETEBUFFERSPROC, DeleteBuffers)                                                                 \
	X(PFNGLCREATEVERTEXARRAYSPROC, CreateVertexArrays)                                                       \
	X(PFNGLVERTEXARRAYVERTEXBUFFERPROC, VertexArrayVertexBuffer)                                             \
	X(PFNGLVERTEXARRAYATTRIBFORMATPROC, VertexArrayAttribFormat)                                             \
	X(PFNGLVERTEXARRAYATTRIBBINDINGPROC, VertexArrayAttribBinding)                                           \
	X(PFNGLENABLEVERTEXARRAYATTRIBPROC, EnableVertexArrayAttrib)                                             \
	X(PFNGLVERTEXARRAYELEMENTBUFFERPROC, VertexArrayElementBuffer)                                           \
	X(PFNGLBINDVERTEXARRAYPROC, BindVertexArray)                                                             \
	X(PFNGLCREATETEXTURESPROC, CreateTextures)                                                               \
	X(PFNGLTEXTURESTORAGE2DPROC, TextureStorage2D)                                                           \
	X(PFNGLTEXTUREPARAMETERIPROC, TextureParameteri)                                                         \
	X(PFNGLTEXTURESUBIMAGE2DPROC, TextureSubImage2D)                                                         \
	X(PFNGLBINDTEXTUREUNITPROC, BindTextureUnit)                                                             \
	X(PFNGLCREATEFRAMEBUFFERSPROC, CreateFramebuffers)                                                       \
	X(PFNGLNAMEDFRAMEBUFFERTEXTUREPROC, NamedFramebufferTexture)                                             \
	X(PFNGLCHECKNAMEDFRAMEBUFFERSTATUSPROC, CheckNamedFramebufferStatus)                                     \
	X(PFNGLBINDFRAMEBUFFERPROC, BindFramebuffer)                                                             \
	X(PFNGLCLEARNAMEDFRAMEBUFFERFVPROC, ClearNamedFramebufferfv)                                             \
	X(PFNGLDRAWARRAYSPROC, DrawArrays)                                                                       \
	X(PFNGLDRAWELEMENTSPROC, DrawElements)                                                                   \
	X(PFNGLDRAWARRAYSINSTANCEDPROC, DrawArraysInstanced)                                                     \
	X(PFNGLMULTIDRAWARRAYSPROC, MultiDrawArrays)                                                             \
	X(PFNGLMULTIDRAWELEMENTSINDIRECTPROC, MultiDrawElementsIndirect)                                         \
	X(PFNGLDISPATCHCOMPUTEPROC, DispatchCompute)                                                             \
	X(PFNGLMEMORYBARRIERPROC, MemoryBarrier)

static struct {
#define X(type, name) type name;
	GL_FUNCS(X)
#undef X
} gl;

/* Loads every entry point. A missing one is noted here, and the tests that need it are reported UNSUPPORTED. */
static void load_gl(void)
{
#define X(type, name)                                                                                            \
	gl.name = (type)eglGetProcAddress("gl" #name);                                                           \
	if (!gl.name)                                                                                            \
		fprintf(stderr, "drawcalls: no entry point gl" #name "\n");
	GL_FUNCS(X)
#undef X
}

/* A test's requirements: true when every listed entry point was loaded. */
static const char *g_reason = "unsupported";

static int need_fns(const void *const *fns, size_t n)
{
	for (size_t i = 0; i < n; i++)
		if (!fns[i]) {
			g_reason = "a GL entry point this test needs is missing (see the note above the table)";
			return 0;
		}
	return 1;
}

#define NEED(...) \
	need_fns((const void *const[]){ __VA_ARGS__ }, sizeof((const void *const[]){ __VA_ARGS__ }) / sizeof(const void *))

/* ---- EGL: a headless OpenGL 4.6 core context ----------------------------------------------------------------- */

static FILE *info;
static int native_gpu_timestamps;
static EGLDisplay dpy;
static EGLContext ctx;
static EGLSurface surf = EGL_NO_SURFACE;

static EGLDisplay get_display(void)
{
	const char *ext = eglQueryString(EGL_NO_DISPLAY, EGL_EXTENSIONS);
	if (ext && strstr(ext, "EGL_MESA_platform_surfaceless")) {
		PFNEGLGETPLATFORMDISPLAYEXTPROC get = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
		if (get) {
			EGLDisplay d = get(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, NULL);
			if (d != EGL_NO_DISPLAY)
				return d;
		}
	}
	return eglGetDisplay(EGL_DEFAULT_DISPLAY);
}

static int create_context(void)
{
	EGLint major, minor, n = 0;
	EGLConfig cfg;
	const EGLint cfg_attribs[] = { EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE };
	const EGLint ctx_attribs[] = {
		EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 6,
		EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE
	};
	const char *dext;

	dpy = get_display();
	if (dpy == EGL_NO_DISPLAY || !eglInitialize(dpy, &major, &minor)) {
		fprintf(stderr, "drawcalls: eglInitialize failed (0x%x)\n", eglGetError());
		return 0;
	}
	fprintf(info, "EGL %d.%d  vendor: %s\n", major, minor, eglQueryString(dpy, EGL_VENDOR));
	if (!eglBindAPI(EGL_OPENGL_API)) {
		fprintf(stderr, "drawcalls: no OpenGL API in EGL\n");
		return 0;
	}
	if (!eglChooseConfig(dpy, cfg_attribs, &cfg, 1, &n) || n < 1) {
		fprintf(stderr, "drawcalls: no EGL config for an OpenGL pbuffer (0x%x)\n", eglGetError());
		return 0;
	}
	ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attribs);
	if (ctx == EGL_NO_CONTEXT) {
		fprintf(stderr, "drawcalls: no OpenGL 4.6 core context (EGL error 0x%x)\n", eglGetError());
		return 0;
	}
	dext = eglQueryString(dpy, EGL_EXTENSIONS);
	if (!(dext && strstr(dext, "EGL_KHR_surfaceless_context"))) {
		const EGLint pb[] = { EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE };
		surf = eglCreatePbufferSurface(dpy, cfg, pb);
		if (surf == EGL_NO_SURFACE) {
			fprintf(stderr, "drawcalls: no pbuffer (0x%x)\n", eglGetError());
			return 0;
		}
	}
	if (!eglMakeCurrent(dpy, surf, surf, ctx)) {
		fprintf(stderr, "drawcalls: eglMakeCurrent failed (0x%x)\n", eglGetError());
		return 0;
	}
	return 1;
}

/* ---- errors, timing, statistics ----------------------------------------------------------------------------- */

/* The first GL error seen after a call in a warm-up round (the timed rounds are not checked call by call). */
static GLenum g_err_code;
static const char *g_err_call;

#define CHECK(chk, call)                                                                                         \
	do {                                                                                                     \
		if (chk)                                                                                         \
			check_call(call);                                                                        \
	} while (0)

static void check_call(const char *call)
{
	GLenum e = gl.GetError();
	if (e && !g_err_code) {
		g_err_code = e;
		g_err_call = call;
	}
}

/* Pops every pending error; returns the first one, or GL_NO_ERROR. */
static GLenum drain_errors(void)
{
	GLenum first = GL_NO_ERROR;
	for (int i = 0; i < 64; i++) {
		GLenum e = gl.GetError();
		if (e == GL_NO_ERROR)
			break;
		if (!first)
			first = e;
	}
	return first;
}

static double now(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b)
{
	double x = *(const double *)a, y = *(const double *)b;
	return (x > y) - (x < y);
}

static double median(double *v, int n)
{
	qsort(v, n, sizeof *v, cmp_double);
	return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

/* The values the loops compute are added here, so no query is dropped as dead code. */
static volatile unsigned sink;

/* ---- shaders ------------------------------------------------------------------------------------------------- */

static const char vs_src[] =
	"#version 460 core\n"
	"layout(location = 0) in vec4 in_pos;\n"
	"void main() { gl_Position = in_pos; }\n";

static const char fs_plain[] =
	"#version 460 core\n"
	"layout(location = 0) uniform vec4 u_color;\n"
	"layout(location = 0) out vec4 frag;\n"
	"void main() { frag = u_color; }\n";

/* Four programs that differ in a constant, for the program switches. */
#define FS_VARIANT(k)                                                                                            \
	"#version 460 core\n"                                                                                    \
	"layout(location = 0) uniform vec4 u_color;\n"                                                           \
	"layout(location = 0) out vec4 frag;\n"                                                                  \
	"void main() { frag = u_color * " #k ".0; }\n"
static const char *const fs_var[4] = { FS_VARIANT(1), FS_VARIANT(2), FS_VARIANT(3), FS_VARIANT(4) };

static const char fs_ublock[] =
	"#version 460 core\n"
	"layout(std140, binding = 0) uniform Color { vec4 color; };\n"
	"layout(location = 0) out vec4 frag;\n"
	"void main() { frag = color; }\n";

static const char fs_tex[] =
	"#version 460 core\n"
	"layout(binding = 0) uniform sampler2D samp;\n"
	"layout(location = 0) out vec4 frag;\n"
	"void main() { frag = texture(samp, vec2(0.5)); }\n";

static const char cs_src[] =
	"#version 460 core\n"
	"layout(local_size_x = 1) in;\n"
	"layout(std430, binding = 0) buffer Words { uint word[]; };\n"
	"void main() { word[0] = word[0] + 1u; }\n";

static GLuint compile_stage(const char *name, GLenum type, const char *src)
{
	GLuint sh = gl.CreateShader(type);
	GLint ok = 0;
	char log[4096] = "";

	gl.ShaderSource(sh, 1, &src, NULL);
	gl.CompileShader(sh);
	gl.GetShaderiv(sh, GL_COMPILE_STATUS, &ok);
	if (!ok) {
		gl.GetShaderInfoLog(sh, sizeof log, NULL, log);
		fprintf(stderr, "drawcalls: %s: compile failed:\n%s\n", name, log);
		return 0;
	}
	return sh;
}

static GLuint link_stages(const char *name, GLuint sh_a, GLuint sh_b)
{
	GLuint prog = gl.CreateProgram();
	GLint ok = 0;
	char log[4096] = "";

	gl.AttachShader(prog, sh_a);
	if (sh_b)
		gl.AttachShader(prog, sh_b);
	gl.LinkProgram(prog);
	gl.GetProgramiv(prog, GL_LINK_STATUS, &ok);
	if (!ok) {
		gl.GetProgramInfoLog(prog, sizeof log, NULL, log);
		fprintf(stderr, "drawcalls: %s: link failed:\n%s\n", name, log);
		return 0;
	}
	return prog;
}

static GLuint make_graphics(const char *name, const char *vs, const char *fs)
{
	GLuint sv = compile_stage(name, GL_VERTEX_SHADER, vs);
	GLuint sf = sv ? compile_stage(name, GL_FRAGMENT_SHADER, fs) : 0;
	GLuint prog = sf ? link_stages(name, sv, sf) : 0;
	if (sv)
		gl.DeleteShader(sv);
	if (sf)
		gl.DeleteShader(sf);
	return prog;
}

static GLuint make_compute(const char *name, const char *cs)
{
	GLuint sc = compile_stage(name, GL_COMPUTE_SHADER, cs);
	GLuint prog = sc ? link_stages(name, sc, 0) : 0;
	if (sc)
		gl.DeleteShader(sc);
	return prog;
}

/* ---- the common objects: a 64x64 target, a VAO per vertex buffer, the programs, textures and buffers ----------- */

static GLuint fbo, fbo_color, ebo;
static GLuint vao[8], vbo[8];
static GLuint prog_plain, prog_var[4], prog_ublock, prog_tex;
static GLuint ubo_color, upd_buf, tex[16];

/* The objects of one test (the indirect buffer, the compute program and its buffer, the multi-draw arrays), made
 * in its prepare function and released by cleanup(). */
static GLuint lazy_prog, lazy_buf;
static GLint *mfirst;
static GLsizei *mcount;
static GLsizei mranges;

static int setup_common(void)
{
	static const GLuint idx[3] = { 0, 1, 2 };
	static const float tri[3][4] = { { -1, -1, 0, 1 }, { 3, -1, 0, 1 }, { -1, 3, 0, 1 } };
	unsigned char px[64];
	GLenum status, e;
	int i;

	if (!NEED(gl.CreateTextures, gl.TextureStorage2D, gl.CreateFramebuffers, gl.NamedFramebufferTexture,
		  gl.CheckNamedFramebufferStatus, gl.CreateBuffers, gl.NamedBufferStorage, gl.CreateVertexArrays,
		  gl.VertexArrayVertexBuffer, gl.VertexArrayAttribFormat, gl.VertexArrayAttribBinding,
		  gl.EnableVertexArrayAttrib, gl.VertexArrayElementBuffer, gl.TextureParameteri, gl.TextureSubImage2D,
		  gl.CreateShader, gl.ShaderSource, gl.CompileShader, gl.GetShaderiv, gl.GetShaderInfoLog,
		  gl.DeleteShader, gl.CreateProgram, gl.AttachShader, gl.LinkProgram, gl.GetProgramiv,
		  gl.GetProgramInfoLog)) {
		fprintf(stderr, "drawcalls: the common setup needs entry points that are missing (see above)\n");
		return 0;
	}

	gl.CreateTextures(GL_TEXTURE_2D, 1, &fbo_color);
	gl.TextureStorage2D(fbo_color, 1, GL_RGBA8, 64, 64);
	gl.CreateFramebuffers(1, &fbo);
	gl.NamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, fbo_color, 0);
	status = gl.CheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER);
	if (status != GL_FRAMEBUFFER_COMPLETE) {
		fprintf(stderr, "drawcalls: the framebuffer is incomplete (0x%x)\n", status);
		return 0;
	}

	gl.CreateBuffers(1, &ebo);
	gl.NamedBufferStorage(ebo, sizeof idx, idx, 0);
	for (i = 0; i < 8; i++) {
		gl.CreateBuffers(1, &vbo[i]);
		gl.NamedBufferStorage(vbo[i], sizeof tri, tri, 0);
		gl.CreateVertexArrays(1, &vao[i]);
		gl.VertexArrayVertexBuffer(vao[i], 0, vbo[i], 0, 4 * sizeof(float));
		gl.VertexArrayAttribFormat(vao[i], 0, 4, GL_FLOAT, GL_FALSE, 0);
		gl.VertexArrayAttribBinding(vao[i], 0, 0);
		gl.EnableVertexArrayAttrib(vao[i], 0);
		gl.VertexArrayElementBuffer(vao[i], ebo);
	}

	/* A program that does not build leaves its handle 0; only the tests that use it are then UNSUPPORTED. */
	prog_plain = make_graphics("plain", vs_src, fs_plain);
	for (i = 0; i < 4; i++)
		prog_var[i] = make_graphics("variant", vs_src, fs_var[i]);
	prog_ublock = make_graphics("uniform block", vs_src, fs_ublock);
	prog_tex = make_graphics("texture", vs_src, fs_tex);

	gl.CreateBuffers(1, &ubo_color);
	gl.NamedBufferStorage(ubo_color, 16, NULL, GL_DYNAMIC_STORAGE_BIT);
	/* 8 KB: [0, 4096) for the subdata updates, [4096, 4160) for the map test. */
	gl.CreateBuffers(1, &upd_buf);
	gl.NamedBufferStorage(upd_buf, 8192, NULL,
			      GL_DYNAMIC_STORAGE_BIT | GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT |
				      GL_MAP_COHERENT_BIT);

	for (i = 0; i < 16; i++) {
		memset(px, i * 16 + 1, sizeof px);
		gl.CreateTextures(GL_TEXTURE_2D, 1, &tex[i]);
		gl.TextureStorage2D(tex[i], 1, GL_RGBA8, 4, 4);
		gl.TextureParameteri(tex[i], GL_TEXTURE_MIN_FILTER, GL_NEAREST);
		gl.TextureParameteri(tex[i], GL_TEXTURE_MAG_FILTER, GL_NEAREST);
		gl.TextureSubImage2D(tex[i], 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, px);
	}

	e = drain_errors();
	if (e) {
		fprintf(stderr, "drawcalls: GL error 0x%04x while setting up the common objects\n", e);
		return 0;
	}
	return 1;
}

/* Binds the state every test starts from: the 64x64 target, full viewport, no blending, depth or scissor, the VAO
 * of vao[0] and the program prog. Returns 0 if the test cannot run. */
static int ready(GLuint prog)
{
	if (!NEED(gl.BindFramebuffer, gl.Viewport, gl.Scissor, gl.Disable, gl.BlendFunc, gl.BlendColor, gl.DepthMask,
		  gl.DepthFunc, gl.ColorMask, gl.ClearColor, gl.BindVertexArray, gl.UseProgram))
		return 0;
	if (!prog) {
		g_reason = "a shader program did not build (see the log above)";
		return 0;
	}
	gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
	gl.Viewport(0, 0, 64, 64);
	gl.Scissor(0, 0, 64, 64);
	gl.Disable(GL_SCISSOR_TEST);
	gl.Disable(GL_BLEND);
	gl.BlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	gl.BlendColor(0, 0, 0, 0);
	gl.Disable(GL_DEPTH_TEST);
	gl.DepthMask(GL_TRUE);
	gl.DepthFunc(GL_LESS);
	gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
	gl.ClearColor(0, 0, 0, 1);
	gl.BindVertexArray(vao[0]);
	gl.UseProgram(prog);
	return 1;
}

static int need_prog(GLuint prog)
{
	if (prog)
		return 1;
	g_reason = "a shader program did not build (see the log above)";
	return 0;
}

/* ---- the tests: each body runs n iterations and returns the number of GL calls it issued ----------------------- */

static long b_draw_arrays(long n, int chk)
{
	for (long i = 0; i < n; i++) {
		gl.DrawArrays(GL_TRIANGLES, 0, 3);
		CHECK(chk, "glDrawArrays");
	}
	return n;
}

static long b_draw_elements(long n, int chk)
{
	for (long i = 0; i < n; i++) {
		gl.DrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_INT, NULL);
		CHECK(chk, "glDrawElements");
	}
	return n;
}

static long b_instanced(long n, int chk, GLsizei instances)
{
	for (long i = 0; i < n; i++) {
		gl.DrawArraysInstanced(GL_TRIANGLES, 0, 3, instances);
		CHECK(chk, "glDrawArraysInstanced");
	}
	return n;
}

static long b_draw_instanced_1(long n, int chk)
{
	return b_instanced(n, chk, 1);
}

static long b_draw_instanced_64(long n, int chk)
{
	return b_instanced(n, chk, 64);
}

/* 16 calls, each with mranges triangles (n / 16 of them), so n triangles per round. */
static long b_multi_draw(long n, int chk)
{
	for (int k = 0; k < 16; k++) {
		gl.MultiDrawArrays(GL_TRIANGLES, mfirst, mcount, mranges);
		CHECK(chk, "glMultiDrawArrays");
	}
	return 16;
}

/* One call per 1024 entries of the indirect buffer, so n / 1024 calls (at least one) and that many draws. */
static long b_multi_indirect(long n, int chk)
{
	long iters = n / 1024 > 0 ? n / 1024 : 1;
	for (long i = 0; i < iters; i++) {
		gl.MultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, NULL, 1024, 0);
		CHECK(chk, "glMultiDrawElementsIndirect");
	}
	return iters;
}

static long b_draw_uniform(long n, int chk)
{
	for (long i = 0; i < n; i++) {
		gl.Uniform4f(0, (GLfloat)(i & 1), 0.5f, 0.25f, 1.0f);
		CHECK(chk, "glUniform4f");
		gl.DrawArrays(GL_TRIANGLES, 0, 3);
		CHECK(chk, "glDrawArrays");
	}
	return 2 * n;
}

static long b_draw_uniform_block(long n, int chk)
{
	GLfloat c[4] = { 0, 0.5f, 0.25f, 1.0f };
	for (long i = 0; i < n; i++) {
		c[0] = (GLfloat)(i & 1);
		gl.NamedBufferSubData(ubo_color, 0, sizeof c, c);
		CHECK(chk, "glNamedBufferSubData");
		gl.DrawArrays(GL_TRIANGLES, 0, 3);
		CHECK(chk, "glDrawArrays");
	}
	return 2 * n;
}

static long b_draw_bind_vao(long n, int chk)
{
	for (long i = 0; i < n; i++) {
		gl.BindVertexArray(vao[i & 7]);
		CHECK(chk, "glBindVertexArray");
		gl.DrawArrays(GL_TRIANGLES, 0, 3);
		CHECK(chk, "glDrawArrays");
	}
	return 2 * n;
}

static long b_draw_bind_program(long n, int chk)
{
	for (long i = 0; i < n; i++) {
		gl.UseProgram(prog_var[i & 3]);
		CHECK(chk, "glUseProgram");
		gl.DrawArrays(GL_TRIANGLES, 0, 3);
		CHECK(chk, "glDrawArrays");
	}
	return 2 * n;
}

static long b_draw_bind_texture(long n, int chk)
{
	for (long i = 0; i < n; i++) {
		gl.BindTextureUnit(0, tex[i & 15]);
		CHECK(chk, "glBindTextureUnit");
		gl.DrawArrays(GL_TRIANGLES, 0, 3);
		CHECK(chk, "glDrawArrays");
	}
	return 2 * n;
}

static long b_state_toggle(long n, int chk)
{
	for (long i = 0; i < n; i++) {
		int odd = (int)(i & 1);
		if (odd)
			gl.Enable(GL_BLEND);
		else
			gl.Disable(GL_BLEND);
		CHECK(chk, "glEnable/glDisable(GL_BLEND)");
		gl.BlendFunc(odd ? GL_ONE : GL_SRC_ALPHA, odd ? GL_ZERO : GL_ONE_MINUS_SRC_ALPHA);
		CHECK(chk, "glBlendFunc");
		gl.DepthMask(odd ? GL_FALSE : GL_TRUE);
		CHECK(chk, "glDepthMask");
		gl.DepthFunc(odd ? GL_LEQUAL : GL_LESS);
		CHECK(chk, "glDepthFunc");
		gl.Viewport(0, 0, 64 - odd, 64);
		CHECK(chk, "glViewport");
		gl.Scissor(0, 0, 64, 64 - odd);
		CHECK(chk, "glScissor");
		gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, odd ? GL_FALSE : GL_TRUE);
		CHECK(chk, "glColorMask");
		gl.DrawArrays(GL_TRIANGLES, 0, 3);
		CHECK(chk, "glDrawArrays");
	}
	return 8 * n;
}

/* No draws: five state calls per iteration, n / 5 iterations. */
static long b_state_only(long n, int chk)
{
	long iters = n / 5 > 0 ? n / 5 : 1;
	for (long i = 0; i < iters; i++) {
		gl.Enable(GL_DEPTH_TEST);
		CHECK(chk, "glEnable");
		gl.Disable(GL_DEPTH_TEST);
		CHECK(chk, "glDisable");
		gl.Viewport(0, 0, 64, 64);
		CHECK(chk, "glViewport");
		gl.BlendColor(0, 0, 0, (GLfloat)(i & 1));
		CHECK(chk, "glBlendColor");
		gl.ClearColor((GLfloat)(i & 1), 0, 0, 1);
		CHECK(chk, "glClearColor");
	}
	return 5 * iters;
}

static long b_getters(long n, int chk)
{
	for (long i = 0; i < n; i++) {
		GLint vp[4] = { 0, 0, 0, 0 };
		const GLubyte *s;
		sink += gl.GetError();
		gl.GetIntegerv(GL_VIEWPORT, vp);
		CHECK(chk, "glGetIntegerv");
		sink += (unsigned)vp[2];
		s = gl.GetString(GL_VERSION);
		CHECK(chk, "glGetString");
		sink += s ? s[0] : 0;
	}
	return 3 * n;
}

static unsigned char blob[4096];

static long b_subdata(long n, int chk, GLsizeiptr size)
{
	for (long i = 0; i < n; i++) {
		blob[0] = (unsigned char)i;
		gl.NamedBufferSubData(upd_buf, 0, size, blob);
		CHECK(chk, "glNamedBufferSubData");
	}
	return n;
}

static long b_subdata_64(long n, int chk)
{
	return b_subdata(n, chk, 64);
}

static long b_subdata_4k(long n, int chk)
{
	return b_subdata(n, chk, 4096);
}

/* Map and unmap of a region of the persistent-coherent buffer, one write through the pointer per mapping. */
static long b_map(long n, int chk)
{
	for (long i = 0; i < n; i++) {
		void *p = gl.MapNamedBufferRange(upd_buf, 4096, 64, GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT);
		CHECK(chk, "glMapNamedBufferRange");
		if (p)
			((volatile unsigned char *)p)[0] = (unsigned char)i;
		gl.UnmapNamedBuffer(upd_buf);
		CHECK(chk, "glUnmapNamedBuffer");
	}
	return 2 * n;
}

static long b_clear(long n, int chk)
{
	for (long i = 0; i < n; i++) {
		gl.Clear(GL_COLOR_BUFFER_BIT);
		CHECK(chk, "glClear");
	}
	return n;
}

static long b_clear_named(long n, int chk)
{
	static const GLfloat color[4] = { 0, 0, 0, 1 };
	for (long i = 0; i < n; i++) {
		gl.ClearNamedFramebufferfv(fbo, GL_COLOR, 0, color);
		CHECK(chk, "glClearNamedFramebufferfv");
	}
	return n;
}

static long b_compute(long n, int chk, int barrier)
{
	for (long i = 0; i < n; i++) {
		gl.DispatchCompute(1, 1, 1);
		CHECK(chk, "glDispatchCompute");
		if (barrier) {
			gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
			CHECK(chk, "glMemoryBarrier");
		}
	}
	return barrier ? 2 * n : n;
}

static long b_compute_plain(long n, int chk)
{
	return b_compute(n, chk, 0);
}

static long b_compute_barrier(long n, int chk)
{
	return b_compute(n, chk, 1);
}

/* The sync round trip itself: a glFinish() and a 16-byte read-back per iteration. */
static long b_readback(long n, int chk)
{
	unsigned char d[16] = { 0 };
	for (long i = 0; i < n; i++) {
		gl.Finish();
		CHECK(chk, "glFinish");
		gl.GetNamedBufferSubData(upd_buf, 0, sizeof d, d);
		CHECK(chk, "glGetNamedBufferSubData");
		sink += d[0];
	}
	return 2 * n;
}

/* ---- the prepare functions: check the entry points and set up what the test's loop needs --------------------- */

static int p_draw_arrays(long n)
{
	return NEED(gl.DrawArrays) && ready(prog_plain);
}

static int p_draw_elements(long n)
{
	return NEED(gl.DrawElements) && ready(prog_plain);
}

static int p_draw_instanced(long n)
{
	return NEED(gl.DrawArraysInstanced) && ready(prog_plain);
}

static int p_multi_draw(long n)
{
	if (!NEED(gl.MultiDrawArrays) || !ready(prog_plain))
		return 0;
	mranges = (GLsizei)(n / 16 > 0 ? n / 16 : 1);
	mfirst = calloc((size_t)mranges, sizeof *mfirst);
	mcount = malloc((size_t)mranges * sizeof *mcount);
	if (!mfirst || !mcount) {
		g_reason = "out of memory";
		return 0;
	}
	for (GLsizei i = 0; i < mranges; i++)
		mcount[i] = 3;
	return 1;
}

static int p_multi_indirect(long n)
{
	typedef struct { GLuint count, instance_count, first, base_vertex, base_instance; } DrawCmd;
	static DrawCmd cmds[1024];

	if (!NEED(gl.MultiDrawElementsIndirect, gl.CreateBuffers, gl.NamedBufferStorage, gl.BindBuffer) ||
	    !ready(prog_plain))
		return 0;
	for (int i = 0; i < 1024; i++)
		cmds[i] = (DrawCmd){ 3, 1, 0, 0, 0 };
	gl.CreateBuffers(1, &lazy_buf);
	gl.NamedBufferStorage(lazy_buf, sizeof cmds, cmds, 0);
	gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER, lazy_buf);
	return 1;
}

static int p_draw_uniform(long n)
{
	return NEED(gl.Uniform4f, gl.DrawArrays) && ready(prog_plain);
}

static int p_draw_uniform_block(long n)
{
	if (!NEED(gl.NamedBufferSubData, gl.BindBufferBase, gl.DrawArrays) || !ready(prog_ublock))
		return 0;
	gl.BindBufferBase(GL_UNIFORM_BUFFER, 0, ubo_color);
	return 1;
}

static int p_draw_bind_vao(long n)
{
	return NEED(gl.BindVertexArray, gl.DrawArrays) && ready(prog_plain);
}

static int p_draw_bind_program(long n)
{
	if (!NEED(gl.UseProgram, gl.DrawArrays) || !ready(prog_plain))
		return 0;
	return need_prog(prog_var[0]) && need_prog(prog_var[1]) && need_prog(prog_var[2]) && need_prog(prog_var[3]);
}

static int p_draw_bind_texture(long n)
{
	return NEED(gl.BindTextureUnit, gl.DrawArrays) && ready(prog_tex);
}

static int p_state_toggle(long n)
{
	return NEED(gl.Enable, gl.Disable, gl.BlendFunc, gl.DepthMask, gl.DepthFunc, gl.Viewport, gl.Scissor,
		    gl.ColorMask, gl.DrawArrays) &&
	       ready(prog_plain);
}

static int p_state_only(long n)
{
	return NEED(gl.Enable, gl.Disable, gl.Viewport, gl.BlendColor, gl.ClearColor) && ready(prog_plain);
}

static int p_getters(long n)
{
	return NEED(gl.GetError, gl.GetIntegerv, gl.GetString);
}

static int p_subdata(long n)
{
	return NEED(gl.NamedBufferSubData);
}

static int p_map(long n)
{
	return NEED(gl.MapNamedBufferRange, gl.UnmapNamedBuffer);
}

static int p_clear(long n)
{
	return NEED(gl.Clear) && ready(prog_plain);
}

static int p_clear_named(long n)
{
	return NEED(gl.ClearNamedFramebufferfv) && ready(prog_plain);
}

static int p_compute(long n)
{
	if (!NEED(gl.DispatchCompute, gl.MemoryBarrier, gl.CreateBuffers, gl.NamedBufferStorage, gl.BindBufferBase,
		  gl.UseProgram) ||
	    !ready(prog_plain))
		return 0;
	lazy_prog = make_compute("compute", cs_src);
	if (!lazy_prog) {
		g_reason = "the compute shader did not build (see the log above)";
		return 0;
	}
	{
		static const GLuint zero = 0;
		gl.CreateBuffers(1, &lazy_buf);
		gl.NamedBufferStorage(lazy_buf, sizeof zero, &zero, 0);
	}
	gl.UseProgram(lazy_prog);
	gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, lazy_buf);
	return 1;
}

static int p_readback(long n)
{
	return NEED(gl.Finish, gl.GetNamedBufferSubData);
}

/* Releases what a test made: a compute program, the indirect or compute buffer, the multi-draw arrays. */
static void cleanup(void)
{
	if (lazy_buf) {
		if (gl.BindBuffer)
			gl.BindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
		if (gl.DeleteBuffers)
			gl.DeleteBuffers(1, &lazy_buf);
		lazy_buf = 0;
	}
	if (lazy_prog) {
		if (gl.DeleteProgram)
			gl.DeleteProgram(lazy_prog);
		lazy_prog = 0;
	}
	free(mfirst);
	free(mcount);
	mfirst = NULL;
	mcount = NULL;
}

/* ---- the test table ---------------------------------------------------------------------------------------- */

struct test {
	const char *name;
	long n;                            /* default iterations */
	long (*body)(long n, int chk);
	int (*prepare)(long n);
	int sync;                          /* the timed loop includes a glFinish(): a sync round trip */
};

static const struct test tests[] = {
	{ "draw_arrays", 100000, b_draw_arrays, p_draw_arrays, 0 },
	{ "draw_elements", 100000, b_draw_elements, p_draw_elements, 0 },
	{ "draw_instanced_1", 100000, b_draw_instanced_1, p_draw_instanced, 0 },
	{ "draw_instanced_64", 100000, b_draw_instanced_64, p_draw_instanced, 0 },
	{ "multi_draw", 100000, b_multi_draw, p_multi_draw, 0 },
	{ "multi_draw_indirect", 100000, b_multi_indirect, p_multi_indirect, 0 },
	{ "draw_uniform", 100000, b_draw_uniform, p_draw_uniform, 0 },
	{ "draw_uniform_block", 100000, b_draw_uniform_block, p_draw_uniform_block, 0 },
	{ "draw_bind_vao", 100000, b_draw_bind_vao, p_draw_bind_vao, 0 },
	{ "draw_bind_program", 100000, b_draw_bind_program, p_draw_bind_program, 0 },
	{ "draw_bind_texture", 100000, b_draw_bind_texture, p_draw_bind_texture, 0 },
	{ "draw_state_toggle", 100000, b_state_toggle, p_state_toggle, 0 },
	{ "state_only", 1000000, b_state_only, p_state_only, 0 },
	{ "getters", 100000, b_getters, p_getters, 0 },
	{ "buffer_update_subdata64", 100000, b_subdata_64, p_subdata, 0 },
	{ "buffer_update_subdata4k", 100000, b_subdata_4k, p_subdata, 0 },
	{ "buffer_update_map", 100000, b_map, p_map, 0 },
	{ "clear_fbo", 100000, b_clear, p_clear, 0 },
	{ "clear_named_fbo", 100000, b_clear_named, p_clear_named, 0 },
	{ "compute_dispatch", 100000, b_compute_plain, p_compute, 0 },
	{ "compute_dispatch_barrier", 100000, b_compute_barrier, p_compute, 0 },
	{ "readback_sync", 200, b_readback, p_readback, 1 },
};

#define NTESTS (sizeof tests / sizeof tests[0])

static void report_unsupported(const char *name, const char *reason, int json)
{
	if (json) {
		fprintf(stderr, "drawcalls: UNSUPPORTED %s: %s\n", name, reason);
		printf("{\"test\":\"%s\",\"unsupported\":\"%s\"}\n", name, reason);
	} else {
		printf("UNSUPPORTED %-26s %s\n", name, reason);
	}
}

/* Runs one test: a warm-up round with a GL error check after every call, then `rounds` timed rounds. Returns 0 if
 * the test ran, 1 if it was UNSUPPORTED. Each round starts after a glFinish() that drains the previous round's work,
 * and has three figures: issue (the loop of calls alone), finish (the glFinish() after the loop) and end-to-end
 * (issue + finish: the whole cost of the calls, which is the fair number for an implementation that defers work to
 * glFinish). For readback_sync the glFinish is part of the loop, so its end-to-end figure is its issue figure. */
static int run_test(const struct test *t, long n_override, int rounds, int json)
{
	long n = n_override > 0 ? n_override : t->n, calls = 0;
	double *buf = malloc(4 * (size_t)rounds * sizeof *buf);
	double *issue = buf, *finish = buf + rounds, *end = buf + 2 * rounds;
	double *gpu_time = buf + 3 * rounds;
	GLuint queries[2] = { 0, 0 };
	const char *reason = NULL;
	char why[160];
	GLenum e;

	if (!buf) {
		fprintf(stderr, "drawcalls: out of memory\n");
		exit(1);
	}
	g_reason = "unsupported";
	g_err_code = GL_NO_ERROR;
	g_err_call = NULL;
	drain_errors();
	if (native_gpu_timestamps)
		gl.GenQueries(2, queries);

	if (!t->prepare(n))
		reason = g_reason;
	else if ((e = drain_errors()) != GL_NO_ERROR) {
		snprintf(why, sizeof why, "GL error 0x%04x while setting up", e);
		reason = why;
	}
	if (!reason) {
		calls = t->body(n, 1);
		gl.Finish();
		if (g_err_code) {
			snprintf(why, sizeof why, "GL error 0x%04x after %s", g_err_code, g_err_call);
			reason = why;
		}
	}
	if (!reason) {
		for (int r = 0; r < rounds; r++) {
			double t0, t1, t2;
			gl.Finish();
			if (native_gpu_timestamps)
				gl.QueryCounter(queries[0], GL_TIMESTAMP);
			t0 = now();
			t->body(n, 0);
			t1 = now();
			if (native_gpu_timestamps)
				gl.QueryCounter(queries[1], GL_TIMESTAMP);
			gl.Finish();
			t2 = now();
			issue[r] = (t1 - t0) * 1e9 / (double)calls;
			finish[r] = (t2 - t1) * 1e3;
			end[r] = t->sync ? issue[r] : (t2 - t0) * 1e9 / (double)calls;
			if (native_gpu_timestamps) {
				GLuint64 start = 0, stop = 0;
				gl.GetQueryObjectui64v(queries[0], GL_QUERY_RESULT, &start);
				gl.GetQueryObjectui64v(queries[1], GL_QUERY_RESULT, &stop);
				gpu_time[r] = stop >= start ? (double)(stop - start) / (double)calls : -1.0;
			}
		}
		e = drain_errors();
		if (e) {
			snprintf(why, sizeof why, "GL error 0x%04x in the timed rounds", e);
			reason = why;
		}
	}
	cleanup();
	if (native_gpu_timestamps)
		gl.DeleteQueries(2, queries);

	if (reason) {
		report_unsupported(t->name, reason, json);
		free(buf);
		return 1;
	}
	{
		double mi = median(issue, rounds), lo = issue[0], hi = issue[rounds - 1];
		double mf = median(finish, rounds);
		double me = median(end, rounds), elo = end[0], ehi = end[rounds - 1];
		if (json) {
			printf("{\"test\":\"%s\",\"n\":%ld,\"calls_per_round\":%ld,\"rounds\":%d,\"ns_per_call\":%.3f,"
			       "\"min_ns_per_call\":%.3f,\"max_ns_per_call\":%.3f,\"finish_ms\":%.4f,\"includes_sync\":%s,"
			       "\"end_to_end_ns_per_call\":%.3f,\"min_end_to_end_ns_per_call\":%.3f,"
			       "\"max_end_to_end_ns_per_call\":%.3f",
			       t->name, n, calls, rounds, mi, lo, hi, mf, t->sync ? "true" : "false", me, elo, ehi);
			if (native_gpu_timestamps)
				printf(",\"instrumented\":true,\"native_gpu_interval_ns_per_call\":%.3f", median(gpu_time, rounds));
			printf("}\n");
		} else {
			printf("%-26s %10ld %10.1f %10.1f %10.1f %10.1f %10.1f %10.1f %10.4f%s\n", t->name, calls, mi, lo, hi,
			       me, elo, ehi, mf, t->sync ? "  sync: includes glFinish" : "");
			if (native_gpu_timestamps)
				printf("  native hardware GPU interval: %.3f ns/call (instrumented)\n", median(gpu_time, rounds));
		}
	}
	free(buf);
	return 0;
}

static void usage(void)
{
	fprintf(stderr, "usage: drawcalls [-t test]... [-n iterations] [-r rounds] [-j] [--native-gpu-timestamps]\ntests:\n");
	for (size_t i = 0; i < NTESTS; i++)
		fprintf(stderr, " %s", tests[i].name);
	fprintf(stderr, "\n");
}

int main(int argc, char **argv)
{
	long n_override = 0;
	int rounds = 7, json = 0, nonly = 0, failed = 0, major = 0, minor = 0;
	const char *only[64];

	for (int i = 1; i < argc; i++) {
		const char *a = argv[i];
		const char *v = i + 1 < argc ? argv[i + 1] : NULL;
		if (!strcmp(a, "-j"))
			json = 1;
		else if (!strcmp(a, "--native-gpu-timestamps"))
			native_gpu_timestamps = 1;
		else if (!strcmp(a, "-t") && v && nonly < 64)
			only[nonly++] = argv[++i];
		else if (!strcmp(a, "-n") && v)
			n_override = atol(argv[++i]);
		else if (!strcmp(a, "-r") && v)
			rounds = atoi(argv[++i]);
		else {
			usage();
			return 2;
		}
	}
	if (rounds < 1 || n_override < 0) {
		fprintf(stderr, "drawcalls: bad arguments\n");
		return 2;
	}
	for (int k = 0; k < nonly; k++) {
		size_t i = 0;
		while (i < NTESTS && strcmp(only[k], tests[i].name))
			i++;
		if (i == NTESTS) {
			fprintf(stderr, "drawcalls: no test named %s\n", only[k]);
			usage();
			return 2;
		}
	}

	info = json ? stderr : stdout;
	if (!create_context())
		return 1;
	load_gl();
	if (!NEED(gl.GetString, gl.GetIntegerv, gl.GetError, gl.Finish)) {
		fprintf(stderr, "drawcalls: cannot run: %s\n", g_reason);
		return 1;
	}
	fprintf(info, "GL_VENDOR:   %s\nGL_RENDERER: %s\nGL_VERSION:  %s\nGLSL:        %s\n", gl.GetString(GL_VENDOR),
		gl.GetString(GL_RENDERER), gl.GetString(GL_VERSION), gl.GetString(GL_SHADING_LANGUAGE_VERSION));
	if (native_gpu_timestamps &&
	    (!strstr((const char *)gl.GetString(GL_VENDOR), "NVIDIA") ||
	     !NEED(gl.GenQueries, gl.DeleteQueries, gl.QueryCounter, gl.GetQueryObjectui64v))) {
		fprintf(stderr, "drawcalls: hardware GPU timestamps require the native NVIDIA GL driver\n");
		return 2;
	}
	gl.GetIntegerv(GL_MAJOR_VERSION, &major);
	gl.GetIntegerv(GL_MINOR_VERSION, &minor);
	if (major < 4 || (major == 4 && minor < 6)) {
		fprintf(stderr, "drawcalls: the context is OpenGL %d.%d, 4.6 is required\n", major, minor);
		return 1;
	}
	if (!setup_common())
		return 1;
	fprintf(info, "rounds: %d timed after one warm-up; iterations: %s\n", rounds,
		n_override ? "as given with -n" : "the default of each test");

	if (!json)
		printf("%-26s %10s %10s %10s %10s %10s %10s %10s %10s\n", "test", "calls/round", "issue ns",
		       "min", "max", "e2e ns", "min", "max", "finish ms");
	for (size_t i = 0; i < NTESTS; i++) {
		int selected = nonly == 0;
		for (int k = 0; k < nonly; k++)
			if (!strcmp(only[k], tests[i].name))
				selected = 1;
		if (selected)
			failed += run_test(&tests[i], n_override, rounds, json);
	}
	if (failed)
		fprintf(stderr, "drawcalls: %d test(s) UNSUPPORTED\n", failed);

	eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
	if (surf != EGL_NO_SURFACE)
		eglDestroySurface(dpy, surf);
	eglDestroyContext(dpy, ctx);
	eglTerminate(dpy);
	return failed ? 1 : 0;
}
