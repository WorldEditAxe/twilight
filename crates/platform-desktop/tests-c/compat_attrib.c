/* Attribute stacks on the compatibility profile of the desktop libGL.so.1 (Dawn): glPushAttrib / glPopAttrib of
 * enables, viewport, clear color, depth, lighting state; client attribute stacks (pixel store); depth queries and
 * overflow / underflow errors. */
#define CHECK_NO_MAIN
#include "check.h"

/* Declarations this file needs beyond gl_decl.h. */
#define GL_CURRENT_BIT 0x1
#define GL_ENABLE_BIT 0x2000
#define GL_COLOR_BUFFER_BIT_ 0x4000
#define GL_LIGHTING_BIT 0x40
#define GL_VIEWPORT_BIT 0x800
#define GL_DEPTH_BUFFER_BIT_ 0x100
#define GL_TEXTURE_BIT 0x40000
#define GL_ALL_ATTRIB_BITS 0xFFFFFFFFu
#define GL_CLIENT_PIXEL_STORE_BIT 0x1
#define GL_CLIENT_ALL_ATTRIB_BITS 0xFFFFFFFFu
#define GL_ATTRIB_STACK_DEPTH 0x0BB0
#define GL_CLIENT_ATTRIB_STACK_DEPTH 0x0BB1
#define GL_MAX_ATTRIB_STACK_DEPTH 0x0D35
#define GL_MAX_CLIENT_ATTRIB_STACK_DEPTH 0x0D3B
#define GL_STACK_OVERFLOW 0x0503
#define GL_STACK_UNDERFLOW 0x0504
#define GL_LIGHTING 0x0B50
#define GL_LIGHT0 0x4000
#define GL_AMBIENT 0x1200
#define GL_POSITION 0x1203
#define GL_DEPTH_TEST 0x0B71
#define GL_DEPTH_FUNC 0x0B74
#define GL_LESS 0x0201
#define GL_GEQUAL 0x0206
#define GL_VIEWPORT 0x0BA2
#define GL_COLOR_CLEAR_VALUE 0x0C22
#define GL_BLEND 0x0BE2
#define GL_MATRIX_MODE 0x0BA0
#define GL_MODELVIEW 0x1700
#define GL_PROJECTION 0x1701
void glPushAttrib(GLbitfield);
void glPopAttrib(void);
void glPushClientAttrib(GLbitfield);
void glPopClientAttrib(void);
void glDepthFunc(GLenum);
void glLightfv(GLenum, GLenum, const GLfloat *);
void glGetLightfv(GLenum, GLenum, GLfloat *);
void glMatrixMode(GLenum);

static GLint geti(GLenum p) {
    GLint v = -1;
    glGetIntegerv(p, &v);
    return v;
}

TEST(enables_round_trip) {
    glDisable(GL_BLEND);
    glDisable(GL_LIGHTING);
    glPushAttrib(GL_ENABLE_BIT);
    glEnable(GL_BLEND);
    glEnable(GL_LIGHTING);
    glEnable(GL_DEPTH_TEST);
    CHECK(glIsEnabled(GL_BLEND) && glIsEnabled(GL_LIGHTING) && glIsEnabled(GL_DEPTH_TEST));
    glPopAttrib();
    CHECK(!glIsEnabled(GL_BLEND));
    CHECK(!glIsEnabled(GL_LIGHTING));
    CHECK(!glIsEnabled(GL_DEPTH_TEST));
    CHECK_GL_OK();
}

TEST(viewport_and_clear_color) {
    GLfloat c[4];
    GLint vp[4];
    glViewport(0, 0, 64, 64);
    glClearColor(0, 0, 0, 0);
    glPushAttrib(GL_VIEWPORT_BIT | GL_COLOR_BUFFER_BIT_);
    glViewport(3, 4, 5, 6);
    glClearColor(0.5f, 0.25f, 0.75f, 1.0f);
    glGetIntegerv(GL_VIEWPORT, vp);
    CHECK(vp[0] == 3 && vp[1] == 4 && vp[2] == 5 && vp[3] == 6);
    glPopAttrib();
    glGetIntegerv(GL_VIEWPORT, vp);
    CHECK(vp[0] == 0 && vp[1] == 0 && vp[2] == 64 && vp[3] == 64);
    glGetFloatv(GL_COLOR_CLEAR_VALUE, c);
    CHECK(c[0] == 0 && c[1] == 0 && c[2] == 0 && c[3] == 0);
    CHECK_GL_OK();
}

TEST(depth_func_and_mask_of_the_group) {
    GLfloat c[4];
    glDepthFunc(GL_LESS);
    glPushAttrib(GL_DEPTH_BUFFER_BIT_);
    glDepthFunc(GL_GEQUAL);
    glEnable(GL_DEPTH_TEST);
    glClearColor(1, 1, 1, 1);
    glPopAttrib();
    CHECK_EQ_INT(geti(GL_DEPTH_FUNC), GL_LESS);
    CHECK(!glIsEnabled(GL_DEPTH_TEST));
    glGetFloatv(GL_COLOR_CLEAR_VALUE, c); /* not in the saved group */
    CHECK(c[0] == 1 && c[3] == 1);
    glClearColor(0, 0, 0, 0);
}

TEST(lighting_state) {
    GLfloat amb[4] = {0.1f, 0.2f, 0.3f, 1.0f}, pos[4] = {0, 0, 1, 0}, got[4];
    GLfloat amb2[4] = {0.9f, 0.9f, 0.9f, 1.0f};
    glLightfv(GL_LIGHT0, GL_AMBIENT, amb);
    glEnable(GL_LIGHT0);
    glPushAttrib(GL_LIGHTING_BIT);
    glLightfv(GL_LIGHT0, GL_AMBIENT, amb2);
    glLightfv(GL_LIGHT0, GL_POSITION, pos);
    glEnable(GL_LIGHTING);
    glDisable(GL_LIGHT0);
    glPopAttrib();
    glGetLightfv(GL_LIGHT0, GL_AMBIENT, got);
    CHECK(got[0] == 0.1f && got[1] == 0.2f && got[2] == 0.3f);
    CHECK(!glIsEnabled(GL_LIGHTING));
    CHECK(glIsEnabled(GL_LIGHT0));
    glDisable(GL_LIGHT0);
    CHECK_GL_OK();
}

TEST(transform_group) {
    glMatrixMode(GL_MODELVIEW);
    glPushAttrib(0x1000 /* GL_TRANSFORM_BIT */);
    glMatrixMode(GL_PROJECTION);
    glPopAttrib();
    CHECK_EQ_INT(geti(GL_MATRIX_MODE), GL_MODELVIEW);
}

TEST(texture_binding) {
    GLuint t[2];
    glGenTextures(2, t);
    glBindTexture(GL_TEXTURE_2D, t[0]);
    glPushAttrib(GL_TEXTURE_BIT);
    glBindTexture(GL_TEXTURE_2D, t[1]);
    glPopAttrib();
    CHECK_EQ_INT(geti(GL_TEXTURE_BINDING_2D), t[0]);
    glBindTexture(GL_TEXTURE_2D, 0);
}

TEST(all_attrib_bits_round_trip) {
    GLfloat c[4];
    GLint vp[4];
    glClearColor(0.25f, 0.5f, 0.75f, 1);
    glViewport(1, 2, 30, 31);
    glPushAttrib(GL_ALL_ATTRIB_BITS);
    glClearColor(0, 0, 0, 0);
    glViewport(0, 0, 64, 64);
    glEnable(GL_BLEND);
    glDepthFunc(GL_GEQUAL);
    glEnable(GL_SCISSOR_TEST);
    glPopAttrib();
    glGetFloatv(GL_COLOR_CLEAR_VALUE, c);
    CHECK(c[0] == 0.25f && c[1] == 0.5f && c[2] == 0.75f && c[3] == 1);
    glGetIntegerv(GL_VIEWPORT, vp);
    CHECK(vp[0] == 1 && vp[1] == 2 && vp[2] == 30 && vp[3] == 31);
    CHECK(!glIsEnabled(GL_BLEND) && !glIsEnabled(GL_SCISSOR_TEST));
    CHECK_EQ_INT(geti(GL_DEPTH_FUNC), GL_LESS);
    glViewport(0, 0, 64, 64);
    glClearColor(0, 0, 0, 0);
}

TEST(stack_depth_and_errors) {
    CHECK_EQ_INT(geti(GL_MAX_ATTRIB_STACK_DEPTH), 16);
    CHECK_EQ_INT(geti(GL_MAX_CLIENT_ATTRIB_STACK_DEPTH), 16);
    EXPECT_ERROR(GL_STACK_UNDERFLOW, glPopAttrib());
    EXPECT_ERROR(GL_STACK_UNDERFLOW, glPopClientAttrib());
    for (int i = 0; i < 16; i++) {
        glPushAttrib(GL_ALL_ATTRIB_BITS);
        CHECK_EQ_INT(geti(GL_ATTRIB_STACK_DEPTH), i + 1);
    }
    EXPECT_ERROR(GL_STACK_OVERFLOW, glPushAttrib(GL_ENABLE_BIT));
    for (int i = 0; i < 16; i++) glPopAttrib();
    CHECK_EQ_INT(geti(GL_ATTRIB_STACK_DEPTH), 0);
    for (int i = 0; i < 16; i++) glPushClientAttrib(GL_CLIENT_ALL_ATTRIB_BITS);
    CHECK_EQ_INT(geti(GL_CLIENT_ATTRIB_STACK_DEPTH), 16);
    EXPECT_ERROR(GL_STACK_OVERFLOW, glPushClientAttrib(GL_CLIENT_PIXEL_STORE_BIT));
    for (int i = 0; i < 16; i++) glPopClientAttrib();
    CHECK_EQ_INT(geti(GL_CLIENT_ATTRIB_STACK_DEPTH), 0);
}

TEST(client_pixel_store) {
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPushClientAttrib(GL_CLIENT_PIXEL_STORE_BIT);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 8);
    CHECK_EQ_INT(geti(GL_UNPACK_ALIGNMENT), 8);
    glPopClientAttrib();
    CHECK_EQ_INT(geti(GL_UNPACK_ALIGNMENT), 1);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
}


int main(int argc, char **argv) {
    char err[512];
    if (!twilight_init()) {
        twilight_last_error(err, sizeof err);
        printf("FAIL init: %s\n", err);
        return 2;
    }
    uint32_t ctx = twilight_context_create(CTX_W, CTX_H, TWILIGHT_PROFILE_COMPAT, 4, 6, 0, 0);
    if (!ctx) {
        twilight_last_error(err, sizeof err);
        printf("FAIL context_create: %s\n", err);
        return 2;
    }
    if (!twilight_make_current(ctx)) { printf("FAIL make_current\n"); return 2; }
    const char *filter = argc > 1 ? argv[1] : NULL;
    int passed = 0, failed = 0;
    for (int i = 0; i < g_ntests; i++) {
        if (filter && !strstr(g_tests[i].name, filter)) continue;
        while (glGetError() != GL_NO_ERROR) {}
        g_test_failures = 0;
        g_current = g_tests[i].name;
        g_tests[i].fn();
        GLenum e = glGetError();
        if (e != GL_NO_ERROR) FAILF("test left GL error %s (0x%x) pending", gl_error_name(e), e);
        if (g_test_failures) { printf("FAIL %s\n", g_current); failed++; }
        else { printf("PASS %s\n", g_current); passed++; }
        fflush(stdout);
    }
    printf("SUMMARY %s: %d passed, %d failed\n", argv[0], passed, failed);
    glFinish();
    twilight_make_current(0);
    twilight_context_destroy(ctx);
    return failed != 0;
}
