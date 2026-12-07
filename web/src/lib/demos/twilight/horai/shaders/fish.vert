#version 460 core
// Fish: one carp mesh, instanced. The body bends in a wave that travels from head to tail (the phase comes from the
// simulation in life.ts, faster when the fish does).
#include "common.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aAlong;      // x: 0 nose .. 1 tail, y: fin
layout(location = 3) in vec4 aPosYaw;
layout(location = 4) in vec4 aParams;     // x length, y phase, z pattern seed, w kind (0 koi, 1 small)

out vec3 vWorld;
out vec3 vNormal;
out vec3 vBody;     // xy: on the unrolled skin, z: fin
out vec2 vParams;

void main() {
  vec3 p = aPosition;
  float s = aAlong.x;
  float wave = sin(aParams.y - s * 4.2) * 0.11 * (0.15 + s * s * 1.2);
  float slope = cos(aParams.y - s * 4.2) * 0.11 * (0.15 + s * s * 1.2) * 4.2;
  p.z += wave;
  vec3 n = normalize(aNormal + vec3(-slope * aNormal.z * 0.3, 0.0, 0.0));
  float c = cos(aPosYaw.w), sn = sin(aPosYaw.w);
  // Local +X is the nose: turn to the heading (yaw from +X towards +Z).
  vec3 q = vec3(c * p.x - sn * p.z, p.y, sn * p.x + c * p.z) * aParams.x;
  vWorld = aPosYaw.xyz + q;
  vNormal = vec3(c * n.x - sn * n.z, n.y, sn * n.x + c * n.z);
  vBody = vec3(aPosition.x, atan(aPosition.z, aPosition.y), aAlong.y);
  vParams = aParams.zw;
  gl_Position = uViewProj * vec4(vWorld, 1.0);
}
