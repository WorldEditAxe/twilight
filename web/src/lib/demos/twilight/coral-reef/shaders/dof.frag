#version 450
// Depth of field at half resolution: a camera under water is close to its subject with the lens wide open, so the
// distance falls out of focus. Each pixel gathers a disc of its neighbours as wide as its own blur (the circle of
// confusion, from its depth); neighbours in front that are sharp do not bleed onto it.
//
//   uA: the scene    uB: its depth
#include "common.glsl"
#include "post.glsl"

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

/** Blur radius, 0..1, of something at view depth z. */
float confusion(float z) {
	return clamp(abs(z - G.lens.x) / z * G.lens.y, 0.0, 1.0);
}

void main() {
	float z = viewDepth(textureLod(uB, vUv, 0.0).r);
	float coc = confusion(z);
	const float MAX_RADIUS = 9.0;                        // in scene pixels
	const int TAPS = 10;
	float spin = dither(gl_FragCoord.xy) * 6.2831853;
	vec3 sum = textureLod(uA, vUv, 0.0).rgb;
	float weight = 1.0;
	for (int i = 0; i < TAPS; i++) {
		// A golden-angle spiral fills the disc evenly.
		float r = sqrt((float(i) + 0.5) / float(TAPS));
		float a = float(i) * 2.39996 + spin;
		vec2 uv = vUv + vec2(cos(a), sin(a)) * r * coc * MAX_RADIUS * G.screen.zw;
		float tapCoc = confusion(viewDepth(textureLod(uB, uv, 0.0).r));
		// A tap counts if its own blur reaches this pixel.
		float w = smoothstep(r * coc - 0.15, r * coc + 0.05, max(tapCoc, coc * 0.35));
		sum += textureLod(uA, uv, 0.0).rgb * w;
		weight += w;
	}
	outColor = vec4(sum / weight, coc);
}
