/* An OpenGL 4.6 path tracer (a Cornell box) in compute shaders, rendered headless through EGL.
 *
 * The same source is built twice (see the Makefile): against Mesa's libEGL / libGL, and against Twilight's (OpenGL
 * 4.6 on WebGPU, Dawn on the desktop). It uses only what a 4.6 core context offers: direct state access (4.5), compute
 * shaders, shader storage buffers, uniform blocks, image load/store, explicit uniform locations, memory barriers.
 * No window system and no GL loader library: EGL creates a surfaceless (or pbuffer) 4.6 core context and every GL
 * entry point comes from eglGetProcAddress.
 *
 *   raytracer [-w width] [-h height] [-s samples] [-d max_depth] [-p samples_per_pass] [-o out.png] [-q]
 */
#define _POSIX_C_SOURCE 200809L
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "shaders.h"

/* ---- GL entry points ---------------------------------------------------------------------------------------- */

#define GL_FUNCS(X)                                                                                              \
	X(PFNGLGETSTRINGPROC, GetString)                                                                         \
	X(PFNGLGETINTEGERVPROC, GetIntegerv)                                                                     \
	X(PFNGLGETERRORPROC, GetError)                                                                           \
	X(PFNGLFINISHPROC, Finish)                                                                               \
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
	X(PFNGLCREATEBUFFERSPROC, CreateBuffers)                                                                 \
	X(PFNGLNAMEDBUFFERSTORAGEPROC, NamedBufferStorage)                                                       \
	X(PFNGLNAMEDBUFFERSUBDATAPROC, NamedBufferSubData)                                                       \
	X(PFNGLBINDBUFFERBASEPROC, BindBufferBase)                                                               \
	X(PFNGLDELETEBUFFERSPROC, DeleteBuffers)                                                                 \
	X(PFNGLCREATETEXTURESPROC, CreateTextures)                                                               \
	X(PFNGLTEXTURESTORAGE2DPROC, TextureStorage2D)                                                           \
	X(PFNGLBINDIMAGETEXTUREPROC, BindImageTexture)                                                           \
	X(PFNGLGETTEXTUREIMAGEPROC, GetTextureImage)                                                             \
	X(PFNGLDELETETEXTURESPROC, DeleteTextures)                                                               \
	X(PFNGLDISPATCHCOMPUTEPROC, DispatchCompute)                                                             \
	X(PFNGLMEMORYBARRIERPROC, MemoryBarrier)                                                                 \
	X(PFNGLUNIFORM2IPROC, Uniform2i)

static struct {
#define X(type, name) type name;
	GL_FUNCS(X)
#undef X
} gl;

static int load_gl(void)
{
	int missing = 0;
#define X(type, name)                                                                                            \
	gl.name = (type)eglGetProcAddress("gl" #name);                                                           \
	if (!gl.name) {                                                                                          \
		fprintf(stderr, "raytracer: missing gl" #name "\n");                                             \
		missing++;                                                                                       \
	}
	GL_FUNCS(X)
#undef X
	return missing == 0;
}

/* ---- EGL: a headless OpenGL 4.6 core context ----------------------------------------------------------------- */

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
		fprintf(stderr, "raytracer: eglInitialize failed (0x%x)\n", eglGetError());
		return 0;
	}
	printf("EGL %d.%d  vendor: %s\n", major, minor, eglQueryString(dpy, EGL_VENDOR));
	if (!eglBindAPI(EGL_OPENGL_API)) {
		fprintf(stderr, "raytracer: no OpenGL API in EGL\n");
		return 0;
	}
	if (!eglChooseConfig(dpy, cfg_attribs, &cfg, 1, &n) || n < 1) {
		fprintf(stderr, "raytracer: no EGL config for an OpenGL pbuffer (0x%x)\n", eglGetError());
		return 0;
	}
	ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attribs);
	if (ctx == EGL_NO_CONTEXT) {
		fprintf(stderr, "raytracer: no OpenGL 4.6 core context (EGL error 0x%x)\n", eglGetError());
		return 0;
	}
	dext = eglQueryString(dpy, EGL_EXTENSIONS);
	if (!(dext && strstr(dext, "EGL_KHR_surfaceless_context"))) {
		const EGLint pb[] = { EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE };
		surf = eglCreatePbufferSurface(dpy, cfg, pb);
		if (surf == EGL_NO_SURFACE) {
			fprintf(stderr, "raytracer: no pbuffer (0x%x)\n", eglGetError());
			return 0;
		}
	}
	if (!eglMakeCurrent(dpy, surf, surf, ctx)) {
		fprintf(stderr, "raytracer: eglMakeCurrent failed (0x%x)\n", eglGetError());
		return 0;
	}
	return 1;
}

/* ---- shaders ------------------------------------------------------------------------------------------------- */

static GLuint make_program(const char *name, const char *src)
{
	GLuint sh = gl.CreateShader(GL_COMPUTE_SHADER);
	GLuint prog;
	GLint ok = 0;
	char log[4096] = "";

	gl.ShaderSource(sh, 1, &src, NULL);
	gl.CompileShader(sh);
	gl.GetShaderiv(sh, GL_COMPILE_STATUS, &ok);
	if (!ok) {
		gl.GetShaderInfoLog(sh, sizeof(log), NULL, log);
		fprintf(stderr, "raytracer: %s: compile failed:\n%s\n", name, log);
		return 0;
	}
	prog = gl.CreateProgram();
	gl.AttachShader(prog, sh);
	gl.LinkProgram(prog);
	gl.GetProgramiv(prog, GL_LINK_STATUS, &ok);
	if (!ok) {
		gl.GetProgramInfoLog(prog, sizeof(log), NULL, log);
		fprintf(stderr, "raytracer: %s: link failed:\n%s\n", name, log);
		return 0;
	}
	gl.DeleteShader(sh);
	return prog;
}

/* ---- the scene (std140 / std430 layouts of raytrace.comp) ---------------------------------------------------- */

typedef struct { float color[4], p[4]; } Material; /* p = type, fuzz, ior, checker */
typedef struct { float cr[4]; int32_t info[4]; } Sphere;
typedef struct { float a[4], b[4], c[4]; } Tri;
typedef struct {
	float cam_pos[4], cam_fwd[4], cam_right[4], cam_up[4];
	float light_c[4], light_u[4], light_v[4], light_e[4];
	int32_t dims[4], pass_info[4];
} Params;

enum { M_DIFFUSE, M_METAL, M_GLASS, M_LIGHT };
enum { MAT_WHITE, MAT_RED, MAT_GREEN, MAT_LIGHT, MAT_FLOOR, MAT_MIRROR, MAT_GLASS, MAT_GOLD, MAT_COPPER, MAT_COUNT };

#define MAX_TRIS 256
static Material materials[MAT_COUNT];
static Sphere spheres[8];
static Tri tris[MAX_TRIS];
static int nspheres, ntris;

static void set_material(int i, float r, float g, float b, int type, float fuzz, float ior, int checker)
{
	materials[i] = (Material){ { r, g, b, 0 }, { (float)type, fuzz, ior, (float)checker } };
}

static void add_tri(const float *a, const float *b, const float *c, int mat)
{
	if (ntris >= MAX_TRIS) {
		fprintf(stderr, "raytracer: too many triangles\n");
		exit(1);
	}
	memcpy(tris[ntris].a, a, 3 * sizeof(float));
	memcpy(tris[ntris].b, b, 3 * sizeof(float));
	memcpy(tris[ntris].c, c, 3 * sizeof(float));
	tris[ntris].a[3] = (float)mat;
	tris[ntris].b[3] = tris[ntris].c[3] = 0;
	ntris++;
}

static void add_quad(const float *a, const float *b, const float *c, const float *d, int mat)
{
	add_tri(a, b, c, mat);
	add_tri(a, c, d, mat);
}

static void add_sphere(float x, float y, float z, float r, int mat)
{
	spheres[nspheres++] = (Sphere){ { x, y, z, r }, { mat, 0, 0, 0 } };
}

static void add_box(float cx, float cz, float half, float height, float angle, int mat)
{
	float s = sinf(angle), c = cosf(angle), v[8][3];
	static const int q[6][4] = { { 0, 1, 2, 3 }, { 4, 7, 6, 5 }, { 0, 4, 5, 1 }, { 1, 5, 6, 2 }, { 2, 6, 7, 3 }, { 3, 7, 4, 0 } };
	for (int i = 0; i < 8; i++) {
		float x = ((i & 1) ^ ((i >> 1) & 1)) ? half : -half; /* corners in order around the base */
		float z = (i & 2) ? half : -half;
		float y = (i & 4) ? height : 0;
		v[i][0] = cx + c * x + s * z;
		v[i][1] = y;
		v[i][2] = cz - s * x + c * z;
	}
	for (int f = 0; f < 6; f++)
		add_quad(v[q[f][0]], v[q[f][1]], v[q[f][2]], v[q[f][3]], mat);
}

static void add_icosahedron(float cx, float cy, float cz, float r, float angle, int mat)
{
	static const int faces[20][3] = {
		{ 0, 11, 5 }, { 0, 5, 1 }, { 0, 1, 7 }, { 0, 7, 10 }, { 0, 10, 11 }, { 1, 5, 9 }, { 5, 11, 4 },
		{ 11, 10, 2 }, { 10, 7, 6 }, { 7, 1, 8 }, { 3, 9, 4 }, { 3, 4, 2 }, { 3, 2, 6 }, { 3, 6, 8 },
		{ 3, 8, 9 }, { 4, 9, 5 }, { 2, 4, 11 }, { 6, 2, 10 }, { 8, 6, 7 }, { 9, 8, 1 }
	};
	const float t = (1.0f + sqrtf(5.0f)) / 2.0f;
	const float base[12][3] = {
		{ -1, t, 0 }, { 1, t, 0 }, { -1, -t, 0 }, { 1, -t, 0 }, { 0, -1, t }, { 0, 1, t },
		{ 0, -1, -t }, { 0, 1, -t }, { t, 0, -1 }, { t, 0, 1 }, { -t, 0, -1 }, { -t, 0, 1 }
	};
	float v[12][3], k = r / sqrtf(1.0f + t * t), s = sinf(angle), c = cosf(angle);
	for (int i = 0; i < 12; i++) {
		v[i][0] = cx + k * (c * base[i][0] + s * base[i][2]);
		v[i][1] = cy + k * base[i][1];
		v[i][2] = cz + k * (-s * base[i][0] + c * base[i][2]);
	}
	for (int f = 0; f < 20; f++)
		add_tri(v[faces[f][0]], v[faces[f][1]], v[faces[f][2]], mat);
}

static void build_scene(void)
{
	static const float lo = -1.0f, hi = 1.0f, ceil_y = 2.0f, ly = 1.995f, lh = 0.3f;
	const float f00[3] = { lo, 0, lo }, f10[3] = { hi, 0, lo }, f11[3] = { hi, 0, hi }, f01[3] = { lo, 0, hi };
	const float c00[3] = { lo, ceil_y, lo }, c10[3] = { hi, ceil_y, lo }, c11[3] = { hi, ceil_y, hi }, c01[3] = { lo, ceil_y, hi };
	const float l00[3] = { -lh, ly, -lh }, l10[3] = { lh, ly, -lh }, l11[3] = { lh, ly, lh }, l01[3] = { -lh, ly, lh };

	set_material(MAT_WHITE, 0.73f, 0.73f, 0.73f, M_DIFFUSE, 0, 0, 0);
	set_material(MAT_RED, 0.65f, 0.05f, 0.05f, M_DIFFUSE, 0, 0, 0);
	set_material(MAT_GREEN, 0.12f, 0.45f, 0.15f, M_DIFFUSE, 0, 0, 0);
	set_material(MAT_LIGHT, 12.0f, 10.5f, 8.5f, M_LIGHT, 0, 0, 0);
	set_material(MAT_FLOOR, 0.80f, 0.80f, 0.80f, M_DIFFUSE, 0, 0, 1);
	set_material(MAT_MIRROR, 0.95f, 0.95f, 0.95f, M_METAL, 0.0f, 0, 0);
	set_material(MAT_GLASS, 0.97f, 0.99f, 1.0f, M_GLASS, 0, 1.5f, 0);
	set_material(MAT_GOLD, 1.0f, 0.78f, 0.34f, M_METAL, 0.08f, 0, 0);
	set_material(MAT_COPPER, 0.95f, 0.50f, 0.35f, M_METAL, 0.25f, 0, 0);

	add_quad(f00, f10, f11, f01, MAT_FLOOR);
	add_quad(c00, c01, c11, c10, MAT_WHITE);
	add_quad(f00, c00, c10, f10, MAT_WHITE);                                           /* back wall (z = -1) */
	add_quad(f00, f01, c01, c00, MAT_RED);                                             /* left wall */
	add_quad(f10, c10, c11, f11, MAT_GREEN);                                           /* right wall */
	add_quad(l00, l10, l11, l01, MAT_LIGHT);                                           /* the light */
	add_box(-0.40f, -0.30f, 0.30f, 1.10f, 0.35f, MAT_WHITE);                           /* tall box */
	add_icosahedron(-0.68f, 0.20f, 0.55f, 0.20f, 0.5f, MAT_COPPER);                    /* faceted metal gem */
	add_sphere(-0.40f, 1.27f, -0.30f, 0.17f, MAT_GOLD);                                /* on the box */
	add_sphere(0.50f, 0.40f, -0.35f, 0.40f, MAT_MIRROR);
	add_sphere(0.12f, 0.28f, 0.50f, 0.28f, MAT_GLASS);
}

/* ---- images -------------------------------------------------------------------------------------------------- */

static uint32_t crc_table[256];

static uint32_t crc32_update(uint32_t crc, const unsigned char *p, size_t n)
{
	for (size_t i = 0; i < n; i++)
		crc = crc_table[(crc ^ p[i]) & 0xff] ^ (crc >> 8);
	return crc;
}

static void put32(unsigned char *p, uint32_t v)
{
	p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v;
}

static void png_chunk(FILE *f, const char *type, const unsigned char *data, uint32_t len)
{
	unsigned char hdr[8], crc[4];
	uint32_t c;
	put32(hdr, len);
	memcpy(hdr + 4, type, 4);
	fwrite(hdr, 1, 8, f);
	if (len)
		fwrite(data, 1, len, f);
	c = crc32_update(0xffffffffu, (const unsigned char *)type, 4);
	c = crc32_update(c, data, len) ^ 0xffffffffu;
	put32(crc, c);
	fwrite(crc, 1, 4, f);
}

/* RGBA8 rows (top row first) to an RGB PNG, deflate "stored" blocks only: no zlib needed. */
static int write_png(const char *path, const unsigned char *rgba, int w, int h)
{
	size_t row = 1 + (size_t)w * 3, raw_len = row * h, pos = 0, z_len;
	unsigned char *raw = malloc(raw_len), *z, ihdr[13];
	uint32_t a = 1, b = 0;
	FILE *f;

	if (!crc_table[1])
		for (uint32_t n = 0; n < 256; n++) {
			uint32_t c = n;
			for (int k = 0; k < 8; k++)
				c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
			crc_table[n] = c;
		}
	for (int y = 0; y < h; y++) {
		raw[y * row] = 0;
		for (int x = 0; x < w; x++)
			memcpy(raw + y * row + 1 + x * 3, rgba + ((size_t)y * w + x) * 4, 3);
	}
	for (size_t i = 0; i < raw_len; i++) {
		a = (a + raw[i]) % 65521;
		b = (b + a) % 65521;
	}
	z_len = 2 + raw_len + 5 * (raw_len / 65535 + 1) + 4;
	z = malloc(z_len);
	z[pos++] = 0x78;
	z[pos++] = 0x01;
	for (size_t off = 0; off < raw_len || off == 0;) {
		size_t n = raw_len - off > 65535 ? 65535 : raw_len - off;
		z[pos++] = (off + n >= raw_len);
		z[pos++] = n & 0xff; z[pos++] = n >> 8;
		z[pos++] = ~n & 0xff; z[pos++] = (~n >> 8) & 0xff;
		memcpy(z + pos, raw + off, n);
		pos += n;
		off += n;
		if (!n)
			break;
	}
	put32(z + pos, (b << 16) | a);
	pos += 4;

	f = fopen(path, "wb");
	if (!f) {
		perror(path);
		free(raw); free(z);
		return 0;
	}
	fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
	put32(ihdr, w); put32(ihdr + 4, h);
	ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = ihdr[11] = ihdr[12] = 0;
	png_chunk(f, "IHDR", ihdr, 13);
	png_chunk(f, "IDAT", z, (uint32_t)pos);
	png_chunk(f, "IEND", NULL, 0);
	fclose(f);
	free(raw);
	free(z);
	return 1;
}

/* ---- main ---------------------------------------------------------------------------------------------------- */

static double now(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int gl_errors(const char *where)
{
	int n = 0;
	for (GLenum e; (e = gl.GetError()) != GL_NO_ERROR && n < 16; n++)
		fprintf(stderr, "raytracer: GL error 0x%04x after %s\n", e, where);
	return n;
}

static GLuint buffer_with(const void *data, size_t size, GLbitfield flags)
{
	GLuint b;
	gl.CreateBuffers(1, &b);
	gl.NamedBufferStorage(b, (GLsizeiptr)size, data, flags);
	return b;
}

int main(int argc, char **argv)
{
	int width = 512, height = 512, spp = 256, depth = 6, per_pass = 4, quiet = 0;
	const char *out = "raytrace.png";
	GLint major = 0, minor = 0, max_inv = 0;
	GLuint prog, resolve, ubo, bmat, bsph, btri, bacc, tex;
	Params params;
	unsigned char *pixels;
	float *zeros;
	size_t npix;
	double t0, t1;
	int passes, done = 0;

	for (int i = 1; i < argc; i++) {
		const char *a = argv[i];
		const char *v = i + 1 < argc ? argv[i + 1] : NULL;
		if (!strcmp(a, "-q")) quiet = 1;
		else if (!strcmp(a, "-w") && v) width = atoi(argv[++i]);
		else if (!strcmp(a, "-h") && v) height = atoi(argv[++i]);
		else if (!strcmp(a, "-s") && v) spp = atoi(argv[++i]);
		else if (!strcmp(a, "-d") && v) depth = atoi(argv[++i]);
		else if (!strcmp(a, "-p") && v) per_pass = atoi(argv[++i]);
		else if (!strcmp(a, "-o") && v) out = argv[++i];
		else {
			fprintf(stderr, "usage: %s [-w width] [-h height] [-s samples] [-d max_depth] [-p samples_per_pass] [-o out.png] [-q]\n", argv[0]);
			return 2;
		}
	}
	if (width < 1 || height < 1 || spp < 1 || depth < 1 || per_pass < 1) {
		fprintf(stderr, "raytracer: bad arguments\n");
		return 2;
	}
	if (per_pass > spp)
		per_pass = spp;

	if (!create_context() || !load_gl())
		return 1;
	printf("GL_VENDOR:   %s\nGL_RENDERER: %s\nGL_VERSION:  %s\nGLSL:        %s\n", gl.GetString(GL_VENDOR),
	       gl.GetString(GL_RENDERER), gl.GetString(GL_VERSION), gl.GetString(GL_SHADING_LANGUAGE_VERSION));
	gl.GetIntegerv(GL_MAJOR_VERSION, &major);
	gl.GetIntegerv(GL_MINOR_VERSION, &minor);
	gl.GetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &max_inv);
	if (major < 4 || (major == 4 && minor < 6)) {
		fprintf(stderr, "raytracer: the context is OpenGL %d.%d, 4.6 is required\n", major, minor);
		return 1;
	}
	if (max_inv < 64) {
		fprintf(stderr, "raytracer: compute work groups of 64 invocations are not supported (%d)\n", max_inv);
		return 1;
	}

	prog = make_program("raytrace.comp", raytrace_comp_src);
	resolve = make_program("resolve.comp", resolve_comp_src);
	if (!prog || !resolve)
		return 1;

	build_scene();
	memset(&params, 0, sizeof(params));
	{
		const float tanh_ = tanf(20.0f * 3.14159265358979f / 180.0f), aspect = (float)width / (float)height;
		const float pos[4] = { 0, 1.0f, 3.75f, 0 }, fwd[4] = { 0, 0, -1, 0 };
		const float right[4] = { tanh_ * aspect, 0, 0, 0 }, up[4] = { 0, tanh_, 0, 0 };
		const float lc[4] = { 0, 1.995f, 0, 0 }, lu[4] = { 0.3f, 0, 0, 0 }, lv[4] = { 0, 0, 0.3f, 0 };
		memcpy(params.cam_pos, pos, sizeof(pos));
		memcpy(params.cam_fwd, fwd, sizeof(fwd));
		memcpy(params.cam_right, right, sizeof(right));
		memcpy(params.cam_up, up, sizeof(up));
		memcpy(params.light_c, lc, sizeof(lc));
		memcpy(params.light_u, lu, sizeof(lu));
		memcpy(params.light_v, lv, sizeof(lv));
		memcpy(params.light_e, materials[MAT_LIGHT].color, sizeof(params.light_e));
		params.dims[0] = width; params.dims[1] = height; params.dims[2] = nspheres; params.dims[3] = ntris;
		params.pass_info[2] = depth;
	}

	npix = (size_t)width * height;
	zeros = calloc(npix, 4 * sizeof(float));
	pixels = malloc(npix * 4);
	ubo = buffer_with(&params, sizeof(params), GL_DYNAMIC_STORAGE_BIT);
	bmat = buffer_with(materials, sizeof(materials), 0);
	bsph = buffer_with(spheres, sizeof(Sphere) * nspheres, 0);
	btri = buffer_with(tris, sizeof(Tri) * ntris, 0);
	bacc = buffer_with(zeros, npix * 4 * sizeof(float), 0);
	gl.CreateTextures(GL_TEXTURE_2D, 1, &tex);
	gl.TextureStorage2D(tex, 1, GL_RGBA8, width, height);
	if (gl_errors("setup"))
		return 1;

	passes = (spp + per_pass - 1) / per_pass;
	if (!quiet)
		printf("scene: %d spheres, %d triangles; %dx%d, %d spp (%d passes of up to %d), depth %d\n", nspheres, ntris,
		       width, height, spp, passes, per_pass, depth);

	gl.UseProgram(prog);
	gl.BindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
	gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bmat);
	gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, bsph);
	gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, btri);
	gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, bacc);
	t0 = now();
	for (int p = 0; p < passes; p++) {
		int n = spp - done < per_pass ? spp - done : per_pass;
		params.pass_info[0] = p;
		params.pass_info[1] = n;
		gl.NamedBufferSubData(ubo, 0, sizeof(params), &params);
		gl.MemoryBarrier(GL_UNIFORM_BARRIER_BIT);
		gl.DispatchCompute((width + 7) / 8, (height + 7) / 8, 1);
		gl.MemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
		done += n;
		if (!quiet && (p % 4 == 3 || p == passes - 1)) {
			gl.Finish();
			printf("\rpass %d/%d", p + 1, passes);
			fflush(stdout);
		}
	}
	gl.Finish();
	t1 = now();
	if (!quiet)
		printf("\n");
	if (gl_errors("the render passes"))
		return 1;

	gl.UseProgram(resolve);
	gl.Uniform2i(0, width, height);
	gl.BindImageTexture(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
	gl.BindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, bacc);
	gl.DispatchCompute((width + 7) / 8, (height + 7) / 8, 1);
	gl.MemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
	gl.GetTextureImage(tex, 0, GL_RGBA, GL_UNSIGNED_BYTE, (GLsizei)(npix * 4), pixels);
	gl.Finish();
	if (gl_errors("the resolve pass"))
		return 1;

	{
		double sum[3] = { 0, 0, 0 };
		uint64_t h = 1469598103934665603ull;
		for (size_t i = 0; i < npix; i++)
			for (int c = 0; c < 3; c++) {
				sum[c] += pixels[i * 4 + c];
				h = (h ^ pixels[i * 4 + c]) * 1099511628211ull;
			}
		printf("render: %dx%d, %d spp, %.3f s, %.2f Mpaths/s\n", width, height, spp, t1 - t0,
		       (double)npix * spp / (t1 - t0) / 1e6);
		printf("image: mean rgb = (%.2f, %.2f, %.2f), fnv1a = %016llx\n", sum[0] / npix, sum[1] / npix, sum[2] / npix,
		       (unsigned long long)h);
	}
	if (!write_png(out, pixels, width, height))
		return 1;
	printf("wrote %s\n", out);

	gl.DeleteBuffers(1, &ubo); gl.DeleteBuffers(1, &bmat); gl.DeleteBuffers(1, &bsph);
	gl.DeleteBuffers(1, &btri); gl.DeleteBuffers(1, &bacc);
	gl.DeleteTextures(1, &tex);
	gl.DeleteProgram(prog);
	gl.DeleteProgram(resolve);
	eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
	if (surf != EGL_NO_SURFACE)
		eglDestroySurface(dpy, surf);
	eglDestroyContext(dpy, ctx);
	eglTerminate(dpy);
	free(zeros);
	free(pixels);
	return 0;
}
