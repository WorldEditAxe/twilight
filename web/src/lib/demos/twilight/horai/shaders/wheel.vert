#version 460 core
// The mill's water wheel: the same vertices as everything built (props.vert), turned by a model matrix, so that the
// same fragment shader (props.frag) gives it the same wood.
#include "common.glsl"

layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;
layout(location = 3) in vec2 aMaterial;   // x: material, y: baked occlusion

uniform mat4 uModel;   // a rotation around the axle, then the wheel's place on the stream

out vec3 vWorld;
out vec3 vRest;
out vec3 vNormal;
out vec2 vUv;
out vec2 vMaterial;

void main() {
  vec4 p = uModel * vec4(aPosition, 1.0);
  vWorld = p.xyz;
  vRest = aPosition;
  vNormal = mat3(uModel) * aNormal;
  vUv = aUv;
  // The part that has just come out of the stream is wet and dark.
  vMaterial = vec2(aMaterial.x, aMaterial.y * mix(0.45, 1.0, smoothstep(0.0, 0.9, p.y)));
  gl_Position = uViewProj * p;
}
