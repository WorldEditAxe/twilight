struct Obj { vec4 rect; float z; uint color; uint aux; uint pad; };
layout(std430, binding = 0) readonly buffer Objs { Obj objs[]; };
layout(std430, binding = 3) readonly buffer Visible { uint visible[]; };
layout(push_constant) uniform P { float w; float h; } p;
layout(location = 0) flat out uint vcolor;
void main() {
  Obj o = objs[OBJ_INDEX];
  vec2 c = vec2(float(gl_VertexIndex & 1), float((gl_VertexIndex >> 1) & 1));
  vec2 px = o.rect.xy + c * o.rect.zw;
  gl_Position = vec4(px.x * 2.0 / p.w - 1.0, px.y * 2.0 / p.h - 1.0, o.z, 1.0);
  vcolor = o.color;
}
