#version 450
#extension GL_EXT_multiview : require
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = 0) in vec4 v_color[];
layout(location = 0) out vec4 g_color;
void main() {
    for (int i = 0; i < 3; i++) {
        gl_Position = gl_in[i].gl_Position;
        g_color = v_color[i];
        // The viewport of the primitive is the view being rendered (QCOM multiview per view viewports).
        gl_ViewportIndex = gl_ViewIndex;
        EmitVertex();
    }
    EndPrimitive();
}
