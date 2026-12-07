#version 450
layout(points) in;
layout(points, max_vertices = 2) out;
layout(location = 0) in vec4 v_color[];
layout(location = 0) out vec4 g_color;
void main() {
    gl_Position = gl_in[0].gl_Position;
    gl_Layer = gl_PrimitiveIDIn & 1;
    g_color = v_color[0];
    EmitVertex();
    EndPrimitive();
}
