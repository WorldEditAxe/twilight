// a mesh workgroup of 64 threads draws 16 rectangles (64 vertices, 32 triangles)
layout(local_size_x = 64) in;
layout(triangles, max_vertices = 64, max_primitives = 32) out;
struct Obj { vec4 rect; float z; uint color; uint aux; uint pad; };
layout(std430, binding = 0) readonly buffer Objs { Obj objs[]; };
layout(push_constant) uniform P { float w; float h; } p;
layout(location = 0) flat out uint vcolor[];
void main() {
  uint t = gl_LocalInvocationID.x;
  uint q = t >> 2, corner = t & 3u;
  uint base = GROUP_INDEX * 16u;
  SetMeshOutputsEXT(64u, 32u);
  Obj o = objs[base + q];
  vec2 c = vec2(float(corner & 1u), float(corner >> 1));
  vec2 px = o.rect.xy + c * o.rect.zw;
  gl_MeshVerticesEXT[t].gl_Position = vec4(px.x * 2.0 / p.w - 1.0, px.y * 2.0 / p.h - 1.0, o.z, 1.0);
  vcolor[t] = o.color;
  if (t < 32u) {
    uint v0 = (t >> 1) * 4u;
    gl_PrimitiveTriangleIndicesEXT[t] = (t & 1u) == 0u ? uvec3(v0, v0 + 1u, v0 + 2u) : uvec3(v0 + 2u, v0 + 1u, v0 + 3u);
  }
}
