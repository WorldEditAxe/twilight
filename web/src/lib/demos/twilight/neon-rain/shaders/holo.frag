#version 450
// Holograms: light hanging in the air. Drawn after the lighting, added to it: scan lines, a shimmer, a stutter.
#include "common.glsl"

layout(set = 1, binding = 3) uniform sampler2D uAtlas;

layout(location = 2) in vec2 vUv;
layout(location = 6) flat in vec4 vA;
layout(location = 7) flat in vec4 vB;
layout(location = 0) out vec4 outColor;

void main() {
	float time = G.camPos.w;
	vec2 uv = vUv;
	float glitch = step(0.93, hash11(floor(time * 9.0) + vB.x * 31.0));
	uv.x += glitch * (hash11(floor(uv.y * 24.0) + floor(time * 9.0)) - 0.5) * 0.12;
	// The three colours come apart a little, as from a cheap projector.
	float r = texture(uAtlas, vA.xy + clamp(uv + vec2(0.006, 0.0), 0.0, 1.0) * vA.zw).a;
	vec4 g = texture(uAtlas, vA.xy + clamp(uv, 0.0, 1.0) * vA.zw);
	float b = texture(uAtlas, vA.xy + clamp(uv - vec2(0.006, 0.0), 0.0, 1.0) * vA.zw).a;
	vec3 tint = g.rgb / max(max3(g.rgb), 0.05);
	vec3 light = tint * vec3(r, g.a, b);
	float scan = 0.65 + 0.35 * sin(uv.y * 240.0 - time * 5.0);
	float sweep = 1.0 + 1.5 * smoothstep(0.03, 0.0, abs(fract(uv.y - time * 0.13 + vB.x) - 0.5));
	float haze = 0.04 * (1.0 - abs(uv.x - 0.5) * 2.0);
	float stutter = 0.75 + 0.25 * step(0.2, hash11(floor(time * 24.0) + vB.x));
	outColor = vec4((light * scan * sweep + tint * haze) * vB.y * stutter, 0.0);
}
