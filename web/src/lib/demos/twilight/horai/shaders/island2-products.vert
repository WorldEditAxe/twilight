#version 460 core
// The konbini's goods: five small meshes (a bottle, a can, a box, a cup of noodles, a bag of snacks), instanced along
// the shelves. An instance is a place, a turn around the vertical and a size, and what makes it its own product: its
// kind, the colour of its brand, a number for its label.
#include "common.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 4) in vec4 aPlace;   // xyz, w: yaw
layout(location = 5) in vec4 aLook;    // x: size, y: kind, z: brand (0..1), w: label seed

out vec3 vWorld;
out vec3 vNormal;
out vec3 vLocal;
out vec3 vLocalNormal;   // the normal before the turn: which face of the pack this is
out vec2 vUv;
out vec3 vLook;

void main() {
  float c = cos(aPlace.w), s = sin(aPlace.w);
  vec3 p = aPosition * aLook.x;
  vWorld = aPlace.xyz + vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
  vNormal = vec3(c * aNormal.x + s * aNormal.z, aNormal.y, -s * aNormal.x + c * aNormal.z);
  vLocal = aPosition;
  vLocalNormal = aNormal;
  vUv = aUv;
  vLook = aLook.yzw;
  gl_Position = uViewProj * vec4(vWorld, 1.0);
}
