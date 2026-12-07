#version 450
// one rectangle per draw, parameters in a uniform buffer bound with a push descriptor
layout(set = 0, binding = 0) uniform Obj { vec4 rect; float z; uint color; } obj;
layout(push_constant) uniform P { float w; float h; } p;
layout(location = 0) flat out uint vcolor;
void main() {
  vec2 c = vec2(float(gl_VertexIndex & 1), float((gl_VertexIndex >> 1) & 1));
  vec2 px = obj.rect.xy + c * obj.rect.zw;
  gl_Position = vec4(px.x * 2.0 / p.w - 1.0, px.y * 2.0 / p.h - 1.0, obj.z, 1.0);
  vcolor = obj.color;
}
