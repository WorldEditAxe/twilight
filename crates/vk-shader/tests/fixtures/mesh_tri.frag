#version 450
#extension GL_EXT_mesh_shader : enable
layout(location = 0) in vec4 color;
layout(location = 1) perprimitiveEXT in vec4 pcolor;
layout(location = 0) out vec4 out_color;
void main() { out_color = color * pcolor; }
