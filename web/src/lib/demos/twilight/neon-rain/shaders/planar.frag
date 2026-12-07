#version 450
// The street as the wet ground sees it: the same geometry drawn for a camera mirrored in the plane y = 0, lit the cheap
// way (its own light, plus the glow of the street around it from the light volume). Alpha: how far the light travelled.
#include "common.glsl"
#include "materials.glsl"

layout(set = 1, binding = 2) uniform sampler3D uFogFar;
layout(set = 1, binding = 3) uniform sampler3D uFog;

layout(location = 0) out vec4 outColor;

void main() {
	if (vWorld.y < 0.02) discard;
	Surface s = material();
	vec3 q = (vWorld + s.normal * 0.5 - G.fogMin.xyz) * G.fogInvSize.xyz;
	vec3 glow = textureLod(uFog, q, 0.0).rgb;
	vec3 color = s.emissive * G.dayAmbient.w + s.albedo * (glow * 0.16 * G.dayAmbient.w + G.dayAmbient.rgb * 0.3) * s.ao;
	// The mirrored eye is where the camera would be under the ground.
	vec3 eye = vec3(G.camPos.x, -G.camPos.y, G.camPos.z);
	float path = length(vWorld - eye);
	float through = exp(-G.fogMin.w * path * 0.6);
	color = color * through + (G.fogAmbient.rgb * 0.02 + G.dayAmbient.rgb * 0.25) * (1.0 - through);
	outColor = vec4(color, path);
}
