#version 450
#extension GL_GOOGLE_include_directive : require
#include "cell_common.glsl"
layout(push_constant) uniform P { uint cell; uint color; } p;
layout(location = 0) flat out uint vcolor;
void main() {
  gl_Position = cell_position(p.cell, uint(gl_VertexIndex));
  vcolor = p.color;
}
