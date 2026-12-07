#version 320 es
// Image-based light, prepared once: the surroundings as a cube map, the same blurred for each roughness, the light
// arriving from a whole hemisphere for each direction, and the table that splits a reflection into scale and bias.
#include "frame.glsl"
#include "brdf.glsl"
#include "sky.glsl"

layout(binding = 0) uniform samplerCube uSource;
uniform int uMode;          // 0 the surroundings, 1 blurred for uRoughness, 2 irradiance, 3 the BRDF table
uniform int uFace;
uniform float uRoughness;

in vec2 vUv;
out vec4 outColor;

vec3 faceDirection(int face, vec2 uv) {
  vec2 p = uv * 2.0 - 1.0;
  if (face == 0) return normalize(vec3(1.0, -p.y, -p.x));
  if (face == 1) return normalize(vec3(-1.0, -p.y, p.x));
  if (face == 2) return normalize(vec3(p.x, 1.0, p.y));
  if (face == 3) return normalize(vec3(p.x, -1.0, -p.y));
  if (face == 4) return normalize(vec3(p.x, -p.y, 1.0));
  return normalize(vec3(-p.x, -p.y, -1.0));
}

void main() {
  if (uMode == 3) {
    // For each (n.v, roughness): how much of a white surrounding a surface with F0 = 0 and F0 = 1 reflects.
    float nv = max(vUv.x, 1e-3), a = max(vUv.y * vUv.y, 0.003);
    vec3 v = vec3(sqrt(1.0 - nv * nv), 0.0, nv);
    vec2 sum = vec2(0.0);
    const uint N = 256u;
    for (uint i = 0u; i < N; i++) {
      vec3 h = importanceGGX(hammersley(i, N), vec3(0.0, 0.0, 1.0), a);
      vec3 l = 2.0 * dot(v, h) * h - v;
      float nl = max(l.z, 0.0), nh = max(h.z, 0.0), vh = max(dot(v, h), 0.0);
      if (nl > 0.0) {
        float vis = visibilitySmith(nv, nl, a) * 4.0 * vh * nl / max(nh, 1e-4);
        float f = pow(1.0 - vh, 5.0);
        sum += vec2((1.0 - f) * vis, f * vis);
      }
    }
    outColor = vec4(sum / float(N), 0.0, 1.0);
    return;
  }
  vec3 n = faceDirection(uFace, vUv);
  if (uMode == 0) {
    outColor = vec4(environmentColor(n), 1.0);
  } else if (uMode == 1) {
    float a = max(uRoughness * uRoughness, 0.003);
    vec3 sum = vec3(0.0);
    float weight = 0.0;
    const uint N = 96u;
    for (uint i = 0u; i < N; i++) {
      vec3 h = importanceGGX(hammersley(i, N), n, a);
      vec3 l = 2.0 * dot(n, h) * h - n;
      float nl = dot(n, l);
      if (nl > 0.0) {
        // Rougher lobes take their samples from blurrier levels, so few samples are enough.
        sum += textureLod(uSource, l, 1.0 + uRoughness * 3.0).rgb * nl;
        weight += nl;
      }
    }
    outColor = vec4(sum / max(weight, 1e-4), 1.0);
  } else {
    // Irradiance: cosine-weighted directions around n.
    vec3 up = abs(n.y) < 0.999 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t = normalize(cross(up, n)), b = cross(n, t);
    vec3 sum = vec3(0.0);
    const uint N = 128u;
    for (uint i = 0u; i < N; i++) {
      vec2 xi = hammersley(i, N);
      float r = sqrt(xi.x), phi = 2.0 * PI * xi.y;
      vec3 l = t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(1.0 - xi.x);
      sum += textureLod(uSource, l, 3.5).rgb;
    }
    outColor = vec4(sum / float(N), 1.0);       // the average radiance; times pi gives irradiance, times albedo / pi the light
  }
}
