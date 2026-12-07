#version 450
layout(lines) in;
layout(line_strip, max_vertices = 4) out;
layout(location = 0) in vec4 v_color[];
layout(location = 0) out vec4 g_color;
layout(location = 1) flat out int g_id;
void main() {
    gl_Position = gl_in[0].gl_Position;
    g_color = v_color[0];
    g_id = gl_PrimitiveIDIn;
    EmitVertex();
    gl_Position = gl_in[1].gl_Position;
    g_color = v_color[1];
    EmitVertex();
    EndPrimitive();
}
