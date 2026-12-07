#version 460 core
// Birds wheeling over the great tree and butterflies over the meadow: 18 vertices each, shaped and flapped here.
#include "common.glsl"

uniform int uKind;     // 0 birds, 1 butterflies
uniform vec4 uOrigin;  // the crown: xyz, radius

out vec3 vColor;
out vec3 vWorld;
out vec3 vNormal;

vec3 butterflyAt(float t, vec4 r, vec3 base) {
  return base + vec3(sin(t * 0.43 + r.x * 30.0) * 3.2 + sin(t * 1.9 + r.y * 9.0) * 0.5,
                     0.7 + 0.45 * sin(t * 0.8 + r.z * 20.0) + 0.14 * sin(t * 5.3 + r.w * 7.0),
                     cos(t * 0.37 + r.w * 30.0) * 3.2 + cos(t * 1.6 + r.x * 9.0) * 0.5);
}
vec3 birdAt(float t, vec4 r) {
  float rad = uOrigin.w * (1.15 + 0.9 * r.x) + 5.0 * sin(t * 0.13 + r.y * 20.0);
  float a = (r.z > 0.5 ? 1.0 : -1.0) * t * 8.5 / rad + r.w * TAU;
  return uOrigin.xyz + vec3(cos(a) * rad + 6.0, 5.0 + 11.0 * r.y + 2.5 * sin(t * 0.21 + r.x * 30.0), sin(a) * rad + 5.0);
}

void main() {
  float id = float(gl_InstanceID) + float(uKind) * 100.0;
  vec4 r = vec4(hash11(id * 1.37 + 0.3), hash11(id * 2.11 + 7.1), hash11(id * 3.71 + 1.9), hash11(id * 5.03 + 4.4));
  float t = uEye.w;
  vec3 p0, p1;
  float size, flap;
  if (uKind == 0) {
    p0 = birdAt(t, r);
    p1 = birdAt(t + 0.1, r);
    size = 0.55 + 0.2 * r.x;
    // Flap in bursts, glide in between.
    float burst = smoothstep(-0.2, 0.4, sin(t * 0.7 + r.w * 20.0));
    flap = sin(t * 13.0 + r.y * 10.0) * 0.75 * burst + 0.12;
    vColor = vec3(0.045, 0.045, 0.055);
  } else {
    float a = r.x * TAU, rad = 20.0 + 26.0 * r.y;
    vec3 base = vec3(cos(a) * rad, 0.0, sin(a) * rad);
    base.y = groundApprox(base.xz);
    p0 = butterflyAt(t, r, base);
    p1 = butterflyAt(t + 0.05, r, base);
    size = 0.075 + 0.03 * r.z;
    flap = sin(t * (30.0 + 8.0 * r.w) + r.y * 10.0) * 1.0 + 0.3;
    vColor = r.w < 0.3 ? vec3(0.9, 0.9, 0.85) : r.w < 0.55 ? vec3(0.95, 0.75, 0.1) : r.w < 0.8 ? vec3(0.25, 0.45, 0.95) : vec3(0.95, 0.4, 0.05);
  }
  size *= smoothstep(0.02, 0.2, uSunColor.w);   // they roost at night
  vec3 fwd = normalize(p1 - p0);
  vec3 right = normalize(cross(fwd, vec3(0.0, 1.0, 0.0)));
  vec3 up = cross(right, fwd);

  // 6 triangles: the body (2), each wing (2).
  int tri = gl_VertexID / 3, corner = gl_VertexID % 3;
  vec3 v;   // x forward, y up, z right
  float wing = uKind == 0 ? 1.0 : 1.5;
  if (tri < 2) {
    vec3 body[4] = vec3[4](vec3(0.5, 0.0, 0.0), vec3(0.0, 0.0, -0.09), vec3(-0.5, 0.0, 0.0), vec3(0.0, 0.0, 0.09));
    int idx[6] = int[6](0, 1, 2, 0, 2, 3);
    v = body[idx[tri * 3 + corner]];
    if (uKind == 1) v.z *= 0.5;
  } else {
    float sgn = tri < 4 ? -1.0 : 1.0;
    float cf = cos(flap), sf = sin(flap);
    vec3 pts[4] = vec3[4](
      vec3(0.22, 0.0, 0.05), vec3(-0.22, 0.0, 0.05),
      vec3(uKind == 0 ? 0.0 : 0.45, sf * 0.85 * wing, cf * 0.85 * wing), vec3(uKind == 0 ? -0.32 : -0.45, sf * 0.7 * wing, cf * 0.7 * wing));
    int idx[6] = int[6](0, 1, 2, 1, 3, 2);
    v = pts[idx[(tri & 1) * 3 + corner]];
    v.z *= sgn;
    if (uKind == 0 && v.z * sgn > 0.5) vColor = vec3(0.09, 0.09, 0.1);
  }
  vec3 world = p0 + (fwd * v.x + up * v.y + right * v.z) * size;
  vWorld = world;
  vNormal = up;
  gl_Position = uViewProj * vec4(world, 1.0);
}
