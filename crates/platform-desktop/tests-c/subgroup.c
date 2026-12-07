/* GL_KHR_shader_subgroup: the subgroup size comes from the adapter's reported range (32 on the NVIDIA device). */
#include "check.h"

#define GL_SUBGROUP_SIZE_KHR 0x9532
#define GL_SUBGROUP_SUPPORTED_STAGES_KHR 0x9533
#define GL_SUBGROUP_SUPPORTED_FEATURES_KHR 0x9534
#define GL_SUBGROUP_QUAD_ALL_STAGES_KHR 0x9535

#ifndef GL_EXTENSIONS
#define GL_EXTENSIONS 0x1F03
#endif
#ifndef GL_NUM_EXTENSIONS
#define GL_NUM_EXTENSIONS 0x821D
#endif
const GLubyte *glGetStringi(GLenum, GLuint);

static int has_extension(const char *name) {
    GLint n = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &n);
    for (GLint i = 0; i < n; i++)
        if (strcmp((const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i), name) == 0) return 1;
    return 0;
}

TEST(subgroup_size_and_extensions) {
    GLint v = -1;
    glGetIntegerv(GL_SUBGROUP_SIZE_KHR, &v);
    CHECK_GL_OK();
    CHECK_EQ_INT(v, 32);
    glGetIntegerv(GL_SUBGROUP_SUPPORTED_FEATURES_KHR, &v);
    CHECK_EQ_INT(v, 0x1ff);
    glGetIntegerv(GL_SUBGROUP_SUPPORTED_STAGES_KHR, &v);
    CHECK(v != 0);
    GLboolean b = GL_FALSE;
    glGetBooleanv(GL_SUBGROUP_QUAD_ALL_STAGES_KHR, &b);
    CHECK(b == GL_TRUE);
    CHECK_GL_OK();
    CHECK(has_extension("GL_KHR_shader_subgroup"));
    CHECK(has_extension("GL_ARB_shader_ballot"));
}
