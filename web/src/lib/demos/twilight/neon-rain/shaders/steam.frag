#version 450
#include "common.glsl"

layout(set = 1, binding = 0) uniform sampler2D uDepth;
layout(set = 1, binding = 2) uniform sampler2D uNoise;

layout(location = 0) in vec2 vUv;
layout(location = 1) in vec4 vColor;
layout(location = 2) in vec3 vSeed;
layout(location = 0) out vec4 outColor;

void main() {
	float scene = viewZ(texelFetch(uDepth, ivec2(gl_FragCoord.xy), 0).r);
	// Soft against whatever it touches: no hard line where a sprite cuts a wall.
	float soft = saturate((scene - vSeed.z) * 2.5) * saturate(vSeed.z * 1.5 - 0.3);
	float r = length(vUv);
	float wisp = texture(uNoise, vUv * 0.21 + vSeed.xy).r * 0.6 + texture(uNoise, vUv * 0.5 - vSeed.xy).g * 0.4;
	float a = smoothstep(1.0, 0.2, r + (wisp - 0.5) * 0.9) * vColor.a * soft;
	if (a <= 0.002) discard;
	outColor = vec4(vColor.rgb * a, a * 0.6);
}
