#version 460 core
// Everything built or grown as a mesh: the house, the torii, lanterns, the bridge, trunks, branches and roots.
#include "common.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec2 aMaterial;   // x: material, y: baked occlusion

out vec3 vWorld;
out vec3 vRest;
out vec3 vNormal;
out vec2 vUv;
out vec2 vMaterial;

void main() {
  vec3 p = aPosition;
  // The paper strip of the wind chime turns in the wind.
  if (abs(aMaterial.x - 14.0) < 0.5) p.x += windAt(p).x * 0.1 * sin(uEye.w * 5.0);
  vWorld = p;
  vRest = p;
  vNormal = aNormal;
  vUv = aUv;
  vMaterial = aMaterial;
  gl_Position = uViewProj * vec4(p, 1.0);
}
