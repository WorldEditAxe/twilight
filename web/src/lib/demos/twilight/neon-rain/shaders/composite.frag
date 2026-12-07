#version 450
// The lens and the film: bloom and the sideways flare added, colours pulled apart a little towards the corners,
// exposure, a filmic curve that keeps neon coloured instead of bleaching it white, vignette, grain.
#include "common.glsl"

layout(set = 1, binding = 0) uniform sampler2D uScene;
layout(set = 1, binding = 1) uniform sampler2D uBloom;
layout(set = 1, binding = 2) uniform sampler2D uStreak;

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

vec3 curve(vec3 x) {
	// (Hable's filmic curve)
	const float A = 0.22, B = 0.30, C = 0.10, D = 0.20, E = 0.01, F = 0.30;
	return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F;
}

vec3 lens(vec2 uv) {
	vec3 scene = textureLod(uScene, uv, 0.0).rgb;
	vec3 bloom = textureLod(uBloom, uv, 0.0).rgb;
	vec3 streak = textureLod(uStreak, uv, 0.0).rgb;
	return scene + bloom * 0.018 + streak * vec3(0.35, 0.55, 1.0) * 0.12;
}

void main() {
	vec2 centred = vUv - 0.5;
	float r2 = dot(centred, centred);
	// Chromatic aberration: red and blue are magnified a hair differently.
	vec2 shift = centred * r2 * 0.004;
	vec3 color = vec3(lens(vUv + shift).r, lens(vUv).g, lens(vUv - shift).b);
	color *= G.params.z;
	color *= 1.0 - 0.42 * smoothstep(0.12, 0.72, r2 * 1.6);
	// The curve on the brightest channel, the others following: hue survives the highlights; then some of the usual
	// per-channel roll-off, so that the very brightest still burn towards white.
	float peak = max(max3(color), 1e-4);
	vec3 kept = color * (curve(vec3(peak)).r / peak);
	vec3 burnt = curve(color);
	color = mix(kept, burnt, 0.45) / curve(vec3(11.2)).r;
	color = mix(vec3(luma(color)), color, 1.12);
	// Lifted, slightly cool shadows; warm highlights.
	color = color * vec3(1.02, 1.0, 0.97) + vec3(0.0, 0.002, 0.006) * (1.0 - luma(color));
	color = pow(max(color, vec3(0.0)), vec3(1.0 / 2.2));
	float grain = hash21(gl_FragCoord.xy + fract(G.camPos.w) * 91.7) - 0.5;
	color += grain * 0.028 * (1.0 - 0.6 * luma(color));
	outColor = vec4(saturate(color.r), saturate(color.g), saturate(color.b), 1.0);
}
