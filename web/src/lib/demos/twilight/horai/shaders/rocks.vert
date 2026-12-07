#version 460 core
// Boulders and asteroids: one lumpy mesh, instanced with a scale per axis and a quaternion. Asteroids tumble.
#include "common.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aPosKind;   // xyz, w: 0 island rock, 1 asteroid
layout(location = 3) in vec4 aScaleSeed; // xyz scale, w seed
layout(location = 4) in vec4 aQuat;

out vec3 vWorld;
out vec3 vLocal;
out vec3 vNormal;
out vec3 vLocalNormal;
out vec2 vKindSeed;

vec3 qrot(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

void main() {
  vec4 q = aQuat;
  if (aPosKind.w > 0.5) {
    // Tumbling: another rotation around a seeded axis, slowly.
    vec3 axis = normalize(hash33(vec3(aScaleSeed.w * 91.0, 3.0, 7.0)) - 0.5);
    float a = uEye.w * (0.02 + 0.08 * aScaleSeed.w) + aScaleSeed.w * 40.0;
    vec4 spin = vec4(axis * sin(a * 0.5), cos(a * 0.5));
    q = vec4(spin.w * q.xyz + q.w * spin.xyz + cross(spin.xyz, q.xyz), spin.w * q.w - dot(spin.xyz, q.xyz));
  }
  vec3 local = aPosition * aScaleSeed.xyz;
  vWorld = aPosKind.xyz + qrot(q, local);
  vLocal = local + aScaleSeed.w * 37.0;
  vLocalNormal = aNormal;
  vNormal = qrot(q, normalize(aNormal / aScaleSeed.xyz));
  vKindSeed = vec2(aPosKind.w, aScaleSeed.w);
  gl_Position = uViewProj * vec4(vWorld, 1.0);
}
