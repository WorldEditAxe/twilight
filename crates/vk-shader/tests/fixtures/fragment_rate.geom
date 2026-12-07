#version 450
#extension GL_EXT_fragment_shading_rate : require
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = 0) in vec4 v_color[];
layout(location = 0) out vec4 g_color;
void main() {
    for (int i = 0; i < 3; i++) {
        gl_Position = gl_in[i].gl_Position;
        g_color = v_color[i];
        // The rate of the primitive: four pixels tall.
        gl_PrimitiveShadingRateEXT = gl_ShadingRateFlag4VerticalPixelsEXT;
        EmitVertex();
    }
    EndPrimitive();
}
