#version 460 core
// The island's animals: smooth meshes skinned here. Every vertex names two bones and a weight; every instance has
// its bones in a uniform block (a rotation as a quaternion, a translation and a scale each), worked out on the CPU
// by wildlife.ts from what the animal is doing: no animation is stored anywhere.
#include "common.glsl"

const int BONES = 20;
const int STRIDE = 3 + BONES * 2;   // vec4s per instance: two colours, switches, then the bones
const int FIGURES = 64;

layout(std140, binding = 1) uniform Figures {
  vec4 uFigure[STRIDE * FIGURES];
};
uniform int uFirst;   // this draw's first instance in the block

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aSkin;      // bone, second bone, the second's weight
layout(location = 3) in vec3 aColor;
layout(location = 4) in vec4 aLook;      // surface, part, painted feature, tint (0 none, 1..3 the instance's colours, 4 a mix)

#ifndef SHADOW_PASS
out vec3 vWorld;
out vec3 vNormal;
out vec3 vRest;
out vec3 vRestN;   // the rest pose's normal: fur lies and feathers overlap along the animal, whatever it is doing
out vec3 vColor;
out vec3 vAccent;
out vec4 vLook;      // surface, feature, how present the animal is (0..1), a number of its own
#endif

vec3 turn(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

void main() {
  int o = (uFirst + gl_InstanceID) * STRIDE;
  vec4 a = uFigure[o], b = uFigure[o + 1], c = uFigure[o + 2];   // a.w: which parts it has, b.w: present, c.w: seed
  int b0 = o + 3 + int(aSkin.x + 0.5) * 2, b1 = o + 3 + int(aSkin.y + 0.5) * 2;
  vec4 q0 = uFigure[b0], t0 = uFigure[b0 + 1], q1 = uFigure[b1], t1 = uFigure[b1 + 1];
  vec3 p = mix(turn(q0, aPosition) * t0.w + t0.xyz, turn(q1, aPosition) * t1.w + t1.xyz, aSkin.z);
  // Antlers, a cock's tail: such parts are all in the mesh, and shrink to nothing on the animals without them.
  int part = int(aLook.y + 0.5);
  bool worn = ((int(a.w + 0.5) >> part) & 1) == 1;
  if (!worn) p = t0.xyz;
#ifdef SHADOW_PASS
  if (b.w < 0.5) p = t0.xyz;
#else
  vWorld = p;
  vNormal = normalize(mix(turn(q0, aNormal), turn(q1, aNormal), aSkin.z));
  vRest = aPosition;
  vRestN = aNormal;
  int tint = int(aLook.w + 0.5);
  // (Tint 4: the vertex says how much of the first colour over the second, and how bright: a bird's back and belly.)
  vColor = tint == 4 ? mix(b.rgb, a.rgb, aColor.r) * aColor.g : aColor * (tint == 1 ? a.rgb : tint == 2 ? b.rgb : tint == 3 ? c.rgb : vec3(1.0));
  vAccent = c.rgb;
  vLook = vec4(aLook.x, aLook.z, b.w, c.w);
#endif
  gl_Position = worn ? uViewProj * vec4(p, 1.0) : vec4(0.0, 0.0, 2.0, 1.0);
}
