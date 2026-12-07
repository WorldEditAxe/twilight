#version 320 es
// Everything that is placed many times (trees, stones, ferns, grass, leaves): one mesh, a buffer of instances.
#include "frame.glsl"
#include "wind.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec4 aExtra;      // wood, stone: sway, phase, moss, occlusion.  leaves: sway, phase, occlusion, own hue
layout(location = 4) in vec4 iPlace;      // position, scale
layout(location = 5) in vec4 iTurn;       // rotation (quaternion x y z; w is positive), a number 0..1 of its own

// x: how much the wind moves it (0: not at all); y, z: it shrinks away between these distances from the eye;
// w: 1 for leaf cards (the tip of a card flutters), 0 otherwise
uniform vec4 uObject;
// Two levels of detail of the same tree cross-fade: xy the distances between which this one goes from absent to whole;
// z: 1 when it applies.
uniform vec3 uCross;
#ifdef SHADOW_PASS
uniform mat4 uLightViewProj;
#endif

out vec3 vWorld;
out vec3 vNormal;
out vec2 vUv;
out vec4 vExtra;
out vec3 vLocal;
flat out vec4 vInstance;   // x: the instance's own number, y: a second random number, z: scale, w: how much of it is there (cross-fade)

vec3 rotate(vec3 v, vec4 q) {
  return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

void main() {
  vec4 q = vec4(iTurn.xyz, sqrt(max(0.0, 1.0 - dot(iTurn.xyz, iTurn.xyz))));
  vec3 root = iPlace.xyz;
  float shrink = 1.0 - smoothstep(uObject.y, uObject.z, distance(root, uCamera.xyz));
  float scale = iPlace.w * shrink;
  vec3 local = aPosition * scale;
  vec3 world = rotate(local, q) + root;
  vec3 normal = rotate(aNormal, q);
  if (uObject.x > 0.0) {
    float flutter = uObject.w > 0.5 ? fract(aUv.y * 4.0) : 0.0;
    world += windOffset(world, root, aExtra.x, aExtra.y + iTurn.w, flutter, uObject.x * iPlace.w, normal);
  }
  vWorld = world;
  vNormal = normal;
  vUv = aUv;
  vExtra = aExtra;
  vLocal = aPosition * iPlace.w;
  float there = uCross.z > 0.5 ? smoothstep(uCross.x, uCross.y, distance(root, uCamera.xyz)) : 1.0;
  vInstance = vec4(iTurn.w, hash12(root.xz * 7.31), iPlace.w, there);
#ifdef SHADOW_PASS
  gl_Position = uLightViewProj * vec4(world, 1.0);
#else
  gl_Position = uViewProj * vec4(world, 1.0);
#endif
}
