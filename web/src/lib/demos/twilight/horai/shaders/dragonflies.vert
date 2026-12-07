#version 460 core
// Dragonflies over the paddies and the lake: 36 vertices each, no mesh. They hang in the air, dart to another spot
// faster than the eye follows, hang again; the wings beat too fast to see and are drawn as a shimmer.
#include "common.glsl"

uniform vec4 uZone[8];   // where they hover: xyz the middle of a patch of water, w its reach
uniform int uZones;

out vec3 vWorld;
out vec3 vNormal;
out vec4 vColor;   // a: 1 the body, less for the wings

vec3 spot(float k, float id, vec4 zone) {
  vec3 h = hash33(vec3(k, id, 7.0));
  return zone.xyz + vec3((h.x - 0.5) * 2.0 * zone.w, 0.25 + 0.85 * h.y * h.y, (h.z - 0.5) * 2.0 * zone.w);
}

void main() {
  float id = float(gl_InstanceID);
  vec4 zone = uZone[gl_InstanceID % uZones];
  float t = uEye.w * (0.55 + 0.4 * hash11(id * 3.7)) + hash11(id * 1.3) * 40.0;
  float k = floor(t), f = fract(t);
  vec3 a = spot(k, id, zone), b = spot(k + 1.0, id, zone), before = spot(k - 1.0, id, zone);
  float go = smoothstep(0.8, 1.0, f);
  vec3 p = mix(a, b, go);
  p += 0.02 * vec3(sin(uEye.w * 5.0 + id), sin(uEye.w * 7.3 + id * 2.0), cos(uEye.w * 6.1 + id * 3.0)) * (1.0 - go * (1.0 - go) * 4.0);
  // It turns to where it will go just before it leaves.
  vec3 heading = mix(a - before, b - a, smoothstep(0.55, 0.75, f));
  vec3 fwd = normalize(vec3(heading.x, 0.0, heading.z) + vec3(1e-4, 0.0, 0.0));
  vec3 right = vec3(fwd.z, 0.0, -fwd.x);
  vec3 up = vec3(0.0, 1.0, 0.0);
  float size = (0.07 + 0.02 * hash11(id * 9.1)) * smoothstep(0.03, 0.25, uSunColor.w);

  int tri = gl_VertexID / 3, corner = gl_VertexID % 3;
  int idx[6] = int[6](0, 1, 2, 0, 2, 3);
  int c = idx[(tri & 1) * 3 + corner];
  vec3 v;   // x forward, y up, z right
  float kind = hash11(id * 5.9);
  vec3 body = kind < 0.45 ? vec3(0.5, 0.06, 0.03) : kind < 0.75 ? vec3(0.05, 0.22, 0.4) : vec3(0.12, 0.3, 0.08);
  if (tri < 4) {
    // The body: two thin quads crossed, thicker at the thorax.
    vec2 q[4] = vec2[4](vec2(0.45, -1.0), vec2(0.45, 1.0), vec2(-0.55, 1.0), vec2(-0.55, -1.0));
    float w = q[c].x > 0.0 ? 0.055 : 0.014;
    v = tri < 2 ? vec3(q[c].x, 0.0, q[c].y * w) : vec3(q[c].x, q[c].y * w, 0.0);
    vColor = vec4(body, 1.0);
    vNormal = tri < 2 ? up : right;
  } else {
    // Four wings, each a quad, at whatever angle this frame catches them.
    int wing = (tri - 4) / 2;
    float side = wing < 2 ? -1.0 : 1.0, hind = float(wing & 1);
    float beat = sin(uEye.w * 190.0 + id * 2.4 + hind * 1.6) * 0.5 + 0.12;
    vec2 q[4] = vec2[4](vec2(0.1, 0.03), vec2(0.13, 0.62), vec2(-0.04, 0.6), vec2(-0.03, 0.03));
    vec2 w = q[c] + vec2(0.22 - hind * 0.22, 0.0);
    v = vec3(w.x, sin(beat) * w.y, cos(beat) * w.y * side);
    vColor = vec4(0.4, 0.42, 0.4, 0.4);
    vNormal = up;
  }
  vWorld = p + (fwd * v.x + up * v.y + right * v.z) * size;
  gl_Position = uViewProj * vec4(vWorld, 1.0);
}
