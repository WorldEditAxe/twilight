#version 450
#extension GL_GOOGLE_include_directive : require
#include "cell_common.glsl"
layout(constant_id = 0) const uint TINT = 0u;
layout(location = 0) flat out uint vcolor;
void main() {
  uint cell = uint(gl_InstanceIndex);
  gl_Position = cell_position(cell, uint(gl_VertexIndex));
  vcolor = cell_hash(cell) ^ (TINT & 0x00FFFFFFu);
}
