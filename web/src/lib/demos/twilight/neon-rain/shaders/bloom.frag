#version 450
// Bloom, one step: halve (a 13-tap filter that does not shimmer), or double and add (a tent). The first halving keeps
// only what is bright. A third mode smears sideways: the horizontal flare of an anamorphic lens.
#include "common.glsl"

layout(set = 1, binding = 0) uniform sampler2D uSource;
layout(push_constant) uniform Push { vec4 mode; } P;      // x: 0 first halving, 1 halving, 2 doubling, 3 streak; yz: source texel

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

vec3 tap(vec2 offset) { return textureLod(uSource, vUv + offset * P.mode.yz, 0.0).rgb; }

void main() {
	vec3 c;
	if (P.mode.x < 1.5) {
		vec3 a = tap(vec2(-2, -2)), b = tap(vec2(0, -2)), cc = tap(vec2(2, -2)), d = tap(vec2(-2, 0)), e = tap(vec2(0, 0)), f = tap(vec2(2, 0));
		vec3 g = tap(vec2(-2, 2)), h = tap(vec2(0, 2)), i = tap(vec2(2, 2)), j = tap(vec2(-1, -1)), k = tap(vec2(1, -1)), l = tap(vec2(-1, 1)), m = tap(vec2(1, 1));
		if (P.mode.x < 0.5) {
			// Each group of four weighed down by its brightness: one white-hot pixel must not flash.
			vec3 g0 = (j + k + l + m) * 0.25, g1 = (a + b + d + e) * 0.25, g2 = (b + cc + e + f) * 0.25, g3 = (d + e + g + h) * 0.25, g4 = (e + f + h + i) * 0.25;
			float w0 = 1.0 / (1.0 + luma(g0)), w1 = 1.0 / (1.0 + luma(g1)), w2 = 1.0 / (1.0 + luma(g2)), w3 = 1.0 / (1.0 + luma(g3)), w4 = 1.0 / (1.0 + luma(g4));
			c = (g0 * w0 * 0.5 + (g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) * 0.125) / (w0 * 0.5 + (w1 + w2 + w3 + w4) * 0.125);
			c = min(c, vec3(60.0));
		} else c = e * 0.125 + (a + cc + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
	} else if (P.mode.x < 2.5) {
		c = tap(vec2(0)) * 0.25 + (tap(vec2(-1, 0)) + tap(vec2(1, 0)) + tap(vec2(0, -1)) + tap(vec2(0, 1))) * 0.125
			+ (tap(vec2(-1, -1)) + tap(vec2(1, -1)) + tap(vec2(-1, 1)) + tap(vec2(1, 1))) * 0.0625;
	} else {
		c = vec3(0.0);
		float total = 0.0;
		for (int i = -6; i <= 6; i++) {
			float w = exp(-float(i * i) / 15.0);
			vec3 s = tap(vec2(float(i) * 3.0, 0.0));
			c += max(s - P.mode.w, vec3(0.0)) * w;
			total += w;
		}
		c /= total;
	}
	outColor = vec4(c, 1.0);
}
