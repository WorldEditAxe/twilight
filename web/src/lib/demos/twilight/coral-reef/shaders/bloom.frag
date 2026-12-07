#version 450
// Bloom, the glow a lens (or an eye) puts around what is very bright: the sun through the surface, a glint on a fish.
// One shader, three jobs chosen by a push constant: take what is bright from the scene, halve an image, and double
// one while adding it to the next level up (the "dual filter" blur: a few bilinear taps per pass, wide and smooth).
//
//   uA: the image to read
#include "common.glsl"
#include "post.glsl"

layout(push_constant) uniform Push {
	vec2 texel;       // size of a texel of uA, in uv
	float mode;       // 0: bright parts of the scene, 1: downsample, 2: upsample
	float strength;
} P;

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

vec3 down(vec2 uv) {
	vec2 h = P.texel * 0.5;
	vec3 c = textureLod(uA, uv, 0.0).rgb * 4.0;
	c += textureLod(uA, uv + vec2(-h.x, -h.y) * 2.0, 0.0).rgb;
	c += textureLod(uA, uv + vec2(h.x, -h.y) * 2.0, 0.0).rgb;
	c += textureLod(uA, uv + vec2(-h.x, h.y) * 2.0, 0.0).rgb;
	c += textureLod(uA, uv + vec2(h.x, h.y) * 2.0, 0.0).rgb;
	return c / 8.0;
}

vec3 up(vec2 uv) {
	vec2 h = P.texel;
	vec3 c = textureLod(uA, uv + vec2(-2.0 * h.x, 0.0), 0.0).rgb + textureLod(uA, uv + vec2(2.0 * h.x, 0.0), 0.0).rgb;
	c += textureLod(uA, uv + vec2(0.0, -2.0 * h.y), 0.0).rgb + textureLod(uA, uv + vec2(0.0, 2.0 * h.y), 0.0).rgb;
	c += 2.0 * (textureLod(uA, uv + vec2(-h.x, -h.y), 0.0).rgb + textureLod(uA, uv + vec2(h.x, -h.y), 0.0).rgb);
	c += 2.0 * (textureLod(uA, uv + vec2(-h.x, h.y), 0.0).rgb + textureLod(uA, uv + vec2(h.x, h.y), 0.0).rgb);
	return c / 12.0;
}

void main() {
	vec3 c;
	if (P.mode < 0.5) {
		c = down(vUv);
		// Keep what is brighter than the water around it, with a soft knee; and tame single hot pixels.
		float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
		float knee = max(luma - 1.6, 0.0);
		c *= knee / (knee + 1.2) / max(luma, 1e-4) * luma;
		c = min(c, vec3(60.0));
	} else if (P.mode < 1.5) {
		c = down(vUv);
	} else if (P.mode > 2.5) {
		c = textureLod(uA, vUv, 0.0).rgb;                  // a plain copy (the anti-aliased frame, kept for the next)
	} else {
		c = up(vUv);
	}
	outColor = vec4(c * P.strength, 1.0);
}
