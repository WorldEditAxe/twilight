/* Self-contained GL declarations for the C tests (no system GL headers needed): the types, enums and prototypes
 * of the commands the tests call. Add to it when a new test file needs more. */
#ifndef GL_DECL_H
#define GL_DECL_H

#include <stddef.h>
#include <stdint.h>

typedef unsigned int GLenum, GLuint, GLbitfield;
typedef int GLint, GLsizei;
typedef unsigned char GLubyte, GLboolean;
typedef float GLfloat;
typedef double GLdouble;
typedef int64_t GLint64;
typedef uint64_t GLuint64;
typedef ptrdiff_t GLintptr, GLsizeiptr;
typedef struct __GLsync *GLsync;

#define GL_FALSE 0
#define GL_TRUE 1
#define GL_NO_ERROR 0
#define GL_INVALID_ENUM 0x0500
#define GL_INVALID_VALUE 0x0501
#define GL_INVALID_OPERATION 0x0502
#define GL_OUT_OF_MEMORY 0x0505
#define GL_INVALID_FRAMEBUFFER_OPERATION 0x0506
#define GL_CONTEXT_LOST 0x0507

#define GL_COLOR_BUFFER_BIT 0x4000
#define GL_SCISSOR_TEST 0x0C11
#define GL_COLOR_WRITEMASK 0x0C23
#define GL_BYTE 0x1400
#define GL_UNSIGNED_BYTE 0x1401
#define GL_SHORT 0x1402
#define GL_UNSIGNED_SHORT 0x1403
#define GL_INT 0x1404
#define GL_UNSIGNED_INT 0x1405
#define GL_FLOAT 0x1406
#define GL_RED 0x1903
#define GL_GREEN 0x1904
#define GL_BLUE 0x1905
#define GL_ALPHA 0x1906
#define GL_RGB 0x1907
#define GL_RGBA 0x1908
#define GL_BGRA 0x80E1
#define GL_RG 0x8227
#define GL_R8 0x8229
#define GL_R32F 0x822E
#define GL_R32UI 0x8236
#define GL_RG32UI 0x823C
#define GL_RGBA8 0x8058
#define GL_RGBA32UI 0x8D70
#define GL_RED_INTEGER 0x8D94
#define GL_RG_INTEGER 0x8228
#define GL_RGBA_INTEGER 0x8D99

#define GL_PACK_SWAP_BYTES 0x0D00
#define GL_PACK_ROW_LENGTH 0x0D02
#define GL_PACK_SKIP_ROWS 0x0D03
#define GL_PACK_SKIP_PIXELS 0x0D04
#define GL_PACK_ALIGNMENT 0x0D05
#define GL_UNPACK_ALIGNMENT 0x0CF5

/* Buffers */
#define GL_ARRAY_BUFFER 0x8892
#define GL_ELEMENT_ARRAY_BUFFER 0x8893
#define GL_ARRAY_BUFFER_BINDING 0x8894
#define GL_ELEMENT_ARRAY_BUFFER_BINDING 0x8895
#define GL_PIXEL_PACK_BUFFER 0x88EB
#define GL_PIXEL_UNPACK_BUFFER 0x88EC
#define GL_UNIFORM_BUFFER 0x8A11
#define GL_UNIFORM_BUFFER_BINDING 0x8A28
#define GL_UNIFORM_BUFFER_START 0x8A29
#define GL_UNIFORM_BUFFER_SIZE 0x8A2A
#define GL_MAX_UNIFORM_BUFFER_BINDINGS 0x8A2F
#define GL_COPY_READ_BUFFER 0x8F36
#define GL_COPY_WRITE_BUFFER 0x8F37
#define GL_COPY_READ_BUFFER_BINDING 0x8F36
#define GL_COPY_WRITE_BUFFER_BINDING 0x8F37
#define GL_DRAW_INDIRECT_BUFFER 0x8F3F
#define GL_TRANSFORM_FEEDBACK_BUFFER 0x8C8E
#define GL_SHADER_STORAGE_BUFFER 0x90D2
#define GL_SHADER_STORAGE_BUFFER_BINDING 0x90D3
#define GL_SHADER_STORAGE_BUFFER_START 0x90D4
#define GL_SHADER_STORAGE_BUFFER_SIZE 0x90D5
#define GL_ATOMIC_COUNTER_BUFFER 0x92C0
#define GL_TEXTURE_BUFFER 0x8C2A
#define GL_STREAM_DRAW 0x88E0
#define GL_STREAM_READ 0x88E1
#define GL_STREAM_COPY 0x88E2
#define GL_STATIC_DRAW 0x88E4
#define GL_STATIC_READ 0x88E5
#define GL_STATIC_COPY 0x88E6
#define GL_DYNAMIC_DRAW 0x88E8
#define GL_DYNAMIC_READ 0x88E9
#define GL_DYNAMIC_COPY 0x88EA
#define GL_BUFFER_SIZE 0x8764
#define GL_BUFFER_USAGE 0x8765
#define GL_BUFFER_ACCESS 0x88BB
#define GL_BUFFER_MAPPED 0x88BC
#define GL_BUFFER_MAP_POINTER 0x88BD
#define GL_BUFFER_ACCESS_FLAGS 0x911F
#define GL_BUFFER_MAP_LENGTH 0x9120
#define GL_BUFFER_MAP_OFFSET 0x9121
#define GL_BUFFER_IMMUTABLE_STORAGE 0x821F
#define GL_BUFFER_STORAGE_FLAGS 0x8220
#define GL_READ_ONLY 0x88B8
#define GL_WRITE_ONLY 0x88B9
#define GL_READ_WRITE 0x88BA
#define GL_MAP_READ_BIT 0x0001
#define GL_MAP_WRITE_BIT 0x0002
#define GL_MAP_INVALIDATE_RANGE_BIT 0x0004
#define GL_MAP_INVALIDATE_BUFFER_BIT 0x0008
#define GL_MAP_FLUSH_EXPLICIT_BIT 0x0010
#define GL_MAP_UNSYNCHRONIZED_BIT 0x0020
#define GL_MAP_PERSISTENT_BIT 0x0040
#define GL_MAP_COHERENT_BIT 0x0080
#define GL_DYNAMIC_STORAGE_BIT 0x0100
#define GL_CLIENT_STORAGE_BIT 0x0200

/* Sync objects */
#define GL_SYNC_GPU_COMMANDS_COMPLETE 0x9117
#define GL_SYNC_FLUSH_COMMANDS_BIT 0x00000001
#define GL_TIMEOUT_IGNORED 0xFFFFFFFFFFFFFFFFull
#define GL_ALREADY_SIGNALED 0x911A
#define GL_TIMEOUT_EXPIRED 0x911B
#define GL_CONDITION_SATISFIED 0x911C
#define GL_WAIT_FAILED 0x911D
#define GL_OBJECT_TYPE 0x9112
#define GL_SYNC_CONDITION 0x9113
#define GL_SYNC_STATUS 0x9114
#define GL_SYNC_FLAGS 0x9115
#define GL_SYNC_FENCE 0x9116
#define GL_UNSIGNALED 0x9118
#define GL_SIGNALED 0x9119

/* Textures */
#define GL_TEXTURE_2D 0x0DE1
#define GL_TEXTURE_3D 0x806F
#define GL_TEXTURE_2D_ARRAY 0x8C1A
#define GL_TEXTURE_CUBE_MAP 0x8513
#define GL_TEXTURE_CUBE_MAP_POSITIVE_X 0x8515
#define GL_TEXTURE_BINDING_2D 0x8069
#define GL_TEXTURE0 0x84C0
#define GL_TEXTURE_WIDTH 0x1000
#define GL_TEXTURE_HEIGHT 0x1001
#define GL_TEXTURE_INTERNAL_FORMAT 0x1003
#define GL_TEXTURE_MAG_FILTER 0x2800
#define GL_TEXTURE_MIN_FILTER 0x2801
#define GL_TEXTURE_WRAP_S 0x2802
#define GL_NEAREST 0x2600
#define GL_LINEAR 0x2601
#define GL_CLAMP_TO_EDGE 0x812F
#define GL_TEXTURE_BASE_LEVEL 0x813C
#define GL_TEXTURE_MAX_LEVEL 0x813D
#define GL_TEXTURE_IMMUTABLE_FORMAT 0x912F
#define GL_UNPACK_ROW_LENGTH 0x0CF2
#define GL_UNPACK_SKIP_ROWS 0x0CF3
#define GL_UNPACK_SKIP_PIXELS 0x0CF4
#define GL_HALF_FLOAT 0x140B
#define GL_DEPTH_COMPONENT 0x1902
#define GL_STENCIL_INDEX 0x1901
#define GL_DEPTH_STENCIL 0x84F9
#define GL_UNSIGNED_INT_24_8 0x84FA
#define GL_FLOAT_32_UNSIGNED_INT_24_8_REV 0x8DAD
#define GL_DEPTH_COMPONENT16 0x81A5
#define GL_DEPTH_COMPONENT24 0x81A6
#define GL_DEPTH_COMPONENT32F 0x8CAC
#define GL_DEPTH24_STENCIL8 0x88F0
#define GL_DEPTH32F_STENCIL8 0x8CAD
#define GL_STENCIL_INDEX8 0x8D48
#define GL_R16F 0x822D
#define GL_RG16UI 0x823A
#define GL_RGB8 0x8051
#define GL_RGBA32F 0x8814
#define GL_INTERNALFORMAT_SUPPORTED 0x826F
#define GL_SAMPLES 0x80A9
#define GL_NUM_SAMPLE_COUNTS 0x9380
#define GL_RENDERBUFFER 0x8D41
#define GL_MAX_TEXTURE_SIZE 0x0D33


GLenum glGetError(void);
void glFlush(void);
void glFinish(void);
void glEnable(GLenum);
void glDisable(GLenum);
void glScissor(GLint, GLint, GLsizei, GLsizei);
void glClearColor(GLfloat, GLfloat, GLfloat, GLfloat);
void glClear(GLbitfield);
void glColorMask(GLboolean, GLboolean, GLboolean, GLboolean);
void glPixelStorei(GLenum, GLint);
void glReadPixels(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void *);
void glGetIntegerv(GLenum, GLint *);
void glGetInteger64v(GLenum, GLint64 *);
void glGetIntegeri_v(GLenum, GLuint, GLint *);
void glGetInteger64i_v(GLenum, GLuint, GLint64 *);
void glGetBooleanv(GLenum, GLboolean *);

void glGenBuffers(GLsizei, GLuint *);
void glCreateBuffers(GLsizei, GLuint *);
void glDeleteBuffers(GLsizei, const GLuint *);
GLboolean glIsBuffer(GLuint);
void glBindBuffer(GLenum, GLuint);
void glBindBufferBase(GLenum, GLuint, GLuint);
void glBindBufferRange(GLenum, GLuint, GLuint, GLintptr, GLsizeiptr);
void glBufferData(GLenum, GLsizeiptr, const void *, GLenum);
void glNamedBufferData(GLuint, GLsizeiptr, const void *, GLenum);
void glBufferStorage(GLenum, GLsizeiptr, const void *, GLbitfield);
void glNamedBufferStorage(GLuint, GLsizeiptr, const void *, GLbitfield);
void glBufferSubData(GLenum, GLintptr, GLsizeiptr, const void *);
void glNamedBufferSubData(GLuint, GLintptr, GLsizeiptr, const void *);
void glCopyBufferSubData(GLenum, GLenum, GLintptr, GLintptr, GLsizeiptr);
void glCopyNamedBufferSubData(GLuint, GLuint, GLintptr, GLintptr, GLsizeiptr);
void glGetBufferSubData(GLenum, GLintptr, GLsizeiptr, void *);
void glGetNamedBufferSubData(GLuint, GLintptr, GLsizeiptr, void *);
void glClearBufferData(GLenum, GLenum, GLenum, GLenum, const void *);
void glClearNamedBufferData(GLuint, GLenum, GLenum, GLenum, const void *);
void glClearBufferSubData(GLenum, GLenum, GLintptr, GLsizeiptr, GLenum, GLenum, const void *);
void glClearNamedBufferSubData(GLuint, GLenum, GLintptr, GLsizeiptr, GLenum, GLenum, const void *);
void glInvalidateBufferData(GLuint);
void glInvalidateBufferSubData(GLuint, GLintptr, GLsizeiptr);
void glGetBufferParameteriv(GLenum, GLenum, GLint *);
void glGetBufferParameteri64v(GLenum, GLenum, GLint64 *);
void glGetNamedBufferParameteriv(GLuint, GLenum, GLint *);
void glGetNamedBufferParameteri64v(GLuint, GLenum, GLint64 *);
void glGetBufferPointerv(GLenum, GLenum, void **);
void glGetNamedBufferPointerv(GLuint, GLenum, void **);
void *glMapBuffer(GLenum, GLenum);
void *glMapNamedBuffer(GLuint, GLenum);
void *glMapBufferRange(GLenum, GLintptr, GLsizeiptr, GLbitfield);
void *glMapNamedBufferRange(GLuint, GLintptr, GLsizeiptr, GLbitfield);
GLboolean glUnmapBuffer(GLenum);
GLboolean glUnmapNamedBuffer(GLuint);
void glFlushMappedBufferRange(GLenum, GLintptr, GLsizeiptr);
void glFlushMappedNamedBufferRange(GLuint, GLintptr, GLsizeiptr);

GLsync glFenceSync(GLenum, GLbitfield);
void glDeleteSync(GLsync);
GLboolean glIsSync(GLsync);
GLenum glClientWaitSync(GLsync, GLbitfield, GLuint64);
void glWaitSync(GLsync, GLbitfield, GLuint64);
void glGetSynciv(GLsync, GLenum, GLsizei, GLsizei *, GLint *);

void glGenTextures(GLsizei, GLuint *);
void glDeleteTextures(GLsizei, const GLuint *);
void glBindTexture(GLenum, GLuint);
void glActiveTexture(GLenum);
GLboolean glIsTexture(GLuint);
void glTexImage2D(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
void glTexImage3D(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei, GLint, GLenum, GLenum, const void *);
void glTexSubImage2D(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void *);
void glTexStorage2D(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
void glGetTexImage(GLenum, GLint, GLenum, GLenum, void *);
void glGetTexLevelParameteriv(GLenum, GLint, GLenum, GLint *);
void glGetTexParameteriv(GLenum, GLenum, GLint *);
void glTexParameteri(GLenum, GLenum, GLint);
void glGenerateMipmap(GLenum);
void glCopyImageSubData(GLuint, GLenum, GLint, GLint, GLint, GLint, GLuint, GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei);
void glGetInternalformativ(GLenum, GLenum, GLenum, GLsizei, GLint *);

#ifndef GL_VERSION
#define GL_VENDOR 0x1F00
#define GL_RENDERER 0x1F01
#define GL_VERSION 0x1F02
#define GL_FRONT 0x0404
#define GL_BACK 0x0405
#define GL_DEPTH_BUFFER_BIT 0x0100
/* ARB_imaging */
#define GL_CONVOLUTION_2D 0x8011
#define GL_CONVOLUTION_BORDER_MODE 0x8013
#define GL_CONVOLUTION_FILTER_SCALE 0x8014
#define GL_REDUCE 0x8016
#define GL_CONVOLUTION_FORMAT 0x8017
#define GL_CONVOLUTION_WIDTH 0x8018
#define GL_CONVOLUTION_HEIGHT 0x8019
#define GL_HISTOGRAM 0x8024
#define GL_HISTOGRAM_WIDTH 0x8026
#define GL_HISTOGRAM_SINK 0x802D
#define GL_MINMAX 0x802E
#define GL_TABLE_TOO_LARGE 0x8031
#define GL_COLOR_TABLE 0x80D0
#define GL_PROXY_COLOR_TABLE 0x80D3
#define GL_COLOR_TABLE_SCALE 0x80D6
#define GL_COLOR_TABLE_FORMAT 0x80D8
#define GL_COLOR_TABLE_WIDTH 0x80D9
#define GL_POST_COLOR_MATRIX_RED_BIAS 0x80B8
#define GL_COLOR 0x1800
#define GL_COLOR_MATRIX 0x80B1
#define GL_LUMINANCE8 0x8040
#define GL_REPLICATE_BORDER 0x8153
#define GL_CONSTANT_BORDER 0x8151
#define GL_CONVOLUTION_BORDER_COLOR 0x8154
void glColorTable(GLenum, GLenum, GLsizei, GLenum, GLenum, const void *);
void glColorSubTable(GLenum, GLsizei, GLsizei, GLenum, GLenum, const void *);
void glCopyColorTable(GLenum, GLenum, GLint, GLint, GLsizei);
void glGetColorTable(GLenum, GLenum, GLenum, void *);
void glGetColorTableParameteriv(GLenum, GLenum, GLint *);
void glColorTableParameterfv(GLenum, GLenum, const GLfloat *);
void glGetColorTableParameterfv(GLenum, GLenum, GLfloat *);
void glConvolutionFilter2D(GLenum, GLenum, GLsizei, GLsizei, GLenum, GLenum, const void *);
void glConvolutionParameteri(GLenum, GLenum, GLint);
void glGetConvolutionParameteriv(GLenum, GLenum, GLint *);
void glGetConvolutionFilter(GLenum, GLenum, GLenum, void *);
void glHistogram(GLenum, GLsizei, GLenum, GLboolean);
void glResetHistogram(GLenum);
void glGetHistogram(GLenum, GLboolean, GLenum, GLenum, void *);
void glGetHistogramParameteriv(GLenum, GLenum, GLint *);
void glMinmax(GLenum, GLenum, GLboolean);
void glGetMinmax(GLenum, GLboolean, GLenum, GLenum, void *);
void glMatrixMode(GLenum);
void glLoadIdentity(void);
void glScalef(GLfloat, GLfloat, GLfloat);

#endif
const GLubyte *glGetString(GLenum);
void glDrawBuffer(GLenum);
void glReadBuffer(GLenum);
void glViewport(GLint, GLint, GLsizei, GLsizei);

/* display lists (compatibility profile) */
#define GL_COMPILE 0x1300
#define GL_COMPILE_AND_EXECUTE 0x1301
GLuint glGenLists(GLsizei);
void glNewList(GLuint, GLenum);
void glEndList(void);
void glCallList(GLuint);
void glCallLists(GLsizei, GLenum, const void *);
void glListBase(GLuint);
void glDeleteLists(GLuint, GLsizei);
GLboolean glIsList(GLuint);


/* Compatibility pixel transfer, pixel maps, stipple, borders (compat_pixel.c). */
#define GL_RED_SCALE 0x0D14
#define GL_ALPHA_SCALE 0x0D1C
#define GL_INDEX_SHIFT 0x0D12
#define GL_MAP_COLOR 0x0D10
#define GL_ZOOM_X 0x0D16
#define GL_MAX_PIXEL_MAP_TABLE 0x0D34
#define GL_PIXEL_MAP_I_TO_I 0x0C70
#define GL_PIXEL_MAP_I_TO_I_SIZE 0x0CB0
#define GL_PIXEL_MAP_R_TO_R 0x0C76
#define GL_PIXEL_MAP_R_TO_R_SIZE 0x0CB6
#define GL_LUMINANCE 0x1909
#define GL_LUMINANCE_ALPHA 0x190A
#define GL_COLOR_INDEX 0x1900
#define GL_BITMAP 0x1A00
#define GL_TEXTURE_BORDER 0x1005
#define GL_LINE_STIPPLE 0x0B24
#define GL_LINE_STIPPLE_PATTERN 0x0B25
#define GL_LINE_STIPPLE_REPEAT 0x0B26
#define GL_POLYGON_STIPPLE 0x0B42
#define GL_POLYGON_MODE 0x0B40
#define GL_FRONT_AND_BACK 0x0408
#define GL_POINT 0x1B00
#define GL_LINE 0x1B01
#define GL_FILL 0x1B02
void glPixelTransferf(GLenum, GLfloat);
void glPixelTransferi(GLenum, GLint);
void glPixelZoom(GLfloat, GLfloat);
void glPixelMapfv(GLenum, GLsizei, const GLfloat *);
void glPixelMapuiv(GLenum, GLsizei, const GLuint *);
void glPixelMapusv(GLenum, GLsizei, const unsigned short *);
void glGetPixelMapfv(GLenum, GLfloat *);
void glGetPixelMapusv(GLenum, unsigned short *);
void glPolygonStipple(const GLubyte *);
void glGetPolygonStipple(GLubyte *);
void glLineStipple(GLint, unsigned short);
void glPolygonMode(GLenum, GLenum);
void glGetFloatv(GLenum, GLfloat *);
GLboolean glIsEnabled(GLenum);

#define GL_PIXEL_MAP_I_TO_R 0x0C72
#define GL_PIXEL_MAP_I_TO_G 0x0C73
#define GL_PIXEL_MAP_I_TO_B 0x0C74
#define GL_PIXEL_MAP_I_TO_A 0x0C75
void glCopyTexImage2D(GLenum, GLint, GLenum, GLint, GLint, GLsizei, GLsizei, GLint);
void glCopyTexSubImage2D(GLenum, GLint, GLint, GLint, GLint, GLint, GLsizei, GLsizei);

/* ARB_imaging */
#define GL_CONVOLUTION_2D 0x8011
#define GL_CONVOLUTION_BORDER_MODE 0x8013
#define GL_CONVOLUTION_FILTER_SCALE 0x8014
#define GL_REDUCE 0x8016
#define GL_CONVOLUTION_FORMAT 0x8017
#define GL_CONVOLUTION_WIDTH 0x8018
#define GL_CONVOLUTION_HEIGHT 0x8019
#define GL_HISTOGRAM 0x8024
#define GL_HISTOGRAM_WIDTH 0x8026
#define GL_HISTOGRAM_SINK 0x802D
#define GL_MINMAX 0x802E
#define GL_TABLE_TOO_LARGE 0x8031
#define GL_COLOR_TABLE 0x80D0
#define GL_PROXY_COLOR_TABLE 0x80D3
#define GL_COLOR_TABLE_SCALE 0x80D6
#define GL_COLOR_TABLE_FORMAT 0x80D8
#define GL_COLOR_TABLE_WIDTH 0x80D9
#define GL_POST_COLOR_MATRIX_RED_BIAS 0x80B8
#define GL_COLOR 0x1800
#define GL_COLOR_MATRIX 0x80B1
#define GL_LUMINANCE8 0x8040
#define GL_REPLICATE_BORDER 0x8153
#define GL_CONSTANT_BORDER 0x8151
#define GL_CONVOLUTION_BORDER_COLOR 0x8154
void glColorTable(GLenum, GLenum, GLsizei, GLenum, GLenum, const void *);
void glColorSubTable(GLenum, GLsizei, GLsizei, GLenum, GLenum, const void *);
void glCopyColorTable(GLenum, GLenum, GLint, GLint, GLsizei);
void glGetColorTable(GLenum, GLenum, GLenum, void *);
void glGetColorTableParameteriv(GLenum, GLenum, GLint *);
void glColorTableParameterfv(GLenum, GLenum, const GLfloat *);
void glGetColorTableParameterfv(GLenum, GLenum, GLfloat *);
void glConvolutionFilter2D(GLenum, GLenum, GLsizei, GLsizei, GLenum, GLenum, const void *);
void glConvolutionParameteri(GLenum, GLenum, GLint);
void glGetConvolutionParameteriv(GLenum, GLenum, GLint *);
void glGetConvolutionFilter(GLenum, GLenum, GLenum, void *);
void glHistogram(GLenum, GLsizei, GLenum, GLboolean);
void glResetHistogram(GLenum);
void glGetHistogram(GLenum, GLboolean, GLenum, GLenum, void *);
void glGetHistogramParameteriv(GLenum, GLenum, GLint *);
void glMinmax(GLenum, GLenum, GLboolean);
void glGetMinmax(GLenum, GLboolean, GLenum, GLenum, void *);
void glMatrixMode(GLenum);
void glLoadIdentity(void);
void glScalef(GLfloat, GLfloat, GLfloat);

#endif
