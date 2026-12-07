#version 450
// Temporal anti-aliasing. The scene is drawn a fraction of a pixel off each frame; this pass blends it into the
// accumulated picture, found where each point was last frame through its depth. History that no longer fits (something
// moved, a sign flickered) is clamped to the colours around the pixel.
#include "common.glsl"

layout(set = 1, binding = 0) uniform sampler2D uScene;
layout(set = 1, binding = 1) uniform sampler2D uDepth;
layout(set = 1, binding = 2) uniform sampler2D uHistory;

/** The depth buffer at uv as its nearest-texel sampler reads it (the texel uv falls in, clamped to the edge), fetched
 *  directly: the same value, without the work a sampled read costs here. */
float depthAt(vec2 uv) { return texelFetch(uDepth, ivec2(clamp(uv * G.screen.xy, vec2(0.0), G.screen.xy - 1.0)), 0).r; }

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

vec3 squash(vec3 c) { return c / (1.0 + max3(c)); }
vec3 expand(vec3 c) { return c / max(1.0 - max3(c), 1e-3); }

void main() {
	vec2 texel = G.screen.zw;
	// The scene's sample for this pixel sits where the jitter put it.
	vec2 uv = vUv + G.jitter.xy;
	vec3 now = squash(textureLod(uScene, uv, 0.0).rgb);
	vec3 lo = now, hi = now, mean = now, mean2 = now * now;
	float depth = depthAt(uv);
	for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
		if (i == 0 && j == 0) continue;
		vec2 at = uv + vec2(i, j) * texel;
		vec3 c = squash(textureLod(uScene, at, 0.0).rgb);
		mean += c; mean2 += c * c;
		if (i == 0 || j == 0) { lo = min(lo, c); hi = max(hi, c); depth = max(depth, depthAt(at)); }
	}
	mean /= 9.0;
	vec3 deviation = sqrt(max(mean2 / 9.0 - mean * mean, vec3(0.0)));
	lo = max(lo, mean - deviation * 1.6);
	hi = min(hi, mean + deviation * 1.6);

	vec4 before = G.prevViewProj * vec4(worldAt(uv, depth), 1.0);
	vec2 was = before.xy / before.w * 0.5 + 0.5;
	bool known = G.jitter.w > 0.5 && before.w > 0.0 && all(greaterThan(was, vec2(0.0))) && all(lessThan(was, vec2(1.0)));
	vec3 history = clamp(squash(textureLod(uHistory, was, 0.0).rgb), lo, hi);
	float moved = length((was - vUv) * G.outSize.xy);
	float keep = known ? mix(0.92, 0.8, saturate(moved * 0.08)) : 0.0;
	vec3 blended = mix(now, history, keep);
	outColor = vec4(expand(max(blended, vec3(0.0))), 1.0);
}
