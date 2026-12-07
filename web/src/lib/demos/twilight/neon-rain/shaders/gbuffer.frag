#version 450
// The geometry pass: what each pixel is made of, for the lighting pass to light.
//   0: base colour, metalness   1: normal, roughness   2: emitted light, ambient occlusion
#include "common.glsl"
#include "materials.glsl"

layout(location = 0) out vec4 outAlbedo;
layout(location = 1) out vec4 outNormal;
layout(location = 2) out vec4 outEmissive;

void main() {
	Surface s = material();
	outAlbedo = vec4(s.albedo, s.metallic);
	outNormal = vec4(s.normal, s.roughness);
	outEmissive = vec4(s.emissive, s.ao);
}
