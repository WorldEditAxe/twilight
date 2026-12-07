#version 450
layout(triangles, equal_spacing, point_mode) in;
layout(location = 0) in vec4 c_color[];
layout(location = 0) out vec4 e_color;
void main() {
    gl_Position = gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position + gl_TessCoord.z * gl_in[2].gl_Position;
    gl_PointSize = 4.0;
    e_color = c_color[0];
}
