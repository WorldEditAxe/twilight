#version 450
// an instanced pixel aligned rectangle (triangle strip), attributes per instance: rect in pixels, depth, packed colour
layout(location = 0) in vec4 rect;
layout(location = 1) in float z;
layout(location = 2) in uint color;
layout(push_constant) uniform P { float w; float h; } p;
layout(location = 0) flat out uint vcolor;
void main() {
  vec2 c = vec2(float(gl_VertexIndex & 1), float((gl_VertexIndex >> 1) & 1));
  vec2 px = rect.xy + c * rect.zw;
  gl_Position = vec4(px.x * 2.0 / p.w - 1.0, px.y * 2.0 / p.h - 1.0, z, 1.0);
  vcolor = color;
}
