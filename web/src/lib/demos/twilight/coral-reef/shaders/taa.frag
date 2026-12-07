#version 450
// Temporal anti-aliasing. Each frame the whole picture is drawn a fraction of a pixel off (a different fraction each
// frame, sixteen in all); this pass blends the new frame into the accumulated ones, so that every pixel ends up as the
// average of many samples spread across it. Edges stop crawling, fine highlights stop sparkling.
//
// The scene may also be drawn smaller than the picture this pass writes (the Low preset's fixed scale): the accumulated picture
// is at full size, and fills in from the jittered samples of many frames (temporal upscaling).
//
// The camera moves, so "the same pixel last frame" has to be found: the depth gives the point in the world, one
// matrix takes it to where it was on screen last frame. Things that moved on their own (fish, kelp) are not where the history says; so
// the history is clamped to the range of colours around the pixel in the new frame, which discards it where it is wrong.
//
//   uA: the new frame    uB: its depth    uC: the accumulated picture so far
#include "common.glsl"
#include "post.glsl"

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

/** Bright pixels must not outvote their neighbours: weigh in a compressed range. */
vec3 squash(vec3 c) { return c / (1.0 + max(c.r, max(c.g, c.b))); }
vec3 expand(vec3 c) { return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-3); }

/**
 * The history, read with a Catmull-Rom filter (five bilinear taps: Jimenez's arrangement). The picture slides under the
 * history a fraction of a pixel every frame, and reading it bilinearly each time would blur it a little each time.
 */
vec3 historyAt(vec2 uv) {
	vec2 size = 1.0 / G.jitter.zw, position = uv * size;
	vec2 centre = floor(position - 0.5) + 0.5;
	vec2 f = position - centre, f2 = f * f, f3 = f2 * f;
	vec2 w0 = -0.5 * f3 + f2 - 0.5 * f, w1 = 1.5 * f3 - 2.5 * f2 + 1.0, w2 = -1.5 * f3 + 2.0 * f2 + 0.5 * f, w3 = 0.5 * f3 - 0.5 * f2;
	vec2 w12 = w1 + w2;
	vec2 t0 = (centre - 1.0) / size, t3 = (centre + 2.0) / size, t12 = (centre + w2 / w12) / size;
	vec4 c = vec4(textureLod(uC, vec2(t12.x, t0.y), 0.0).rgb, 1.0) * (w12.x * w0.y)
		+ vec4(textureLod(uC, vec2(t0.x, t12.y), 0.0).rgb, 1.0) * (w0.x * w12.y)
		+ vec4(textureLod(uC, vec2(t12.x, t12.y), 0.0).rgb, 1.0) * (w12.x * w12.y)
		+ vec4(textureLod(uC, vec2(t3.x, t12.y), 0.0).rgb, 1.0) * (w3.x * w12.y)
		+ vec4(textureLod(uC, vec2(t12.x, t3.y), 0.0).rgb, 1.0) * (w12.x * w3.y);
	return max(c.rgb / c.a, vec3(0.0));
}

void main() {
	vec2 texel = G.screen.zw;
	// The new frame's sample for this pixel (somewhere within it: that is the jitter), and its neighbourhood.
	vec2 uv = vUv;
	vec3 now = squash(textureLod(uA, uv, 0.0).rgb);
	if (any(isnan(now)) || any(isinf(now))) now = vec3(0.0);
	vec3 lo = now, hi = now, mean = now;
	// The nearest depth around the pixel: an edge belongs to whatever is in front.
	float depth = textureLod(uB, vUv, 0.0).r;
	const vec2 AROUND[4] = vec2[](vec2(-1.0, 0.0), vec2(1.0, 0.0), vec2(0.0, -1.0), vec2(0.0, 1.0));
	for (int i = 0; i < 4; i++) {
		vec3 c = squash(textureLod(uA, uv + AROUND[i] * texel, 0.0).rgb);
		lo = min(lo, c); hi = max(hi, c); mean += c;
		depth = min(depth, textureLod(uB, vUv + AROUND[i] * texel, 0.0).r);
	}
	for (int i = 0; i < 4; i++) {
		vec3 c = squash(textureLod(uA, uv + (AROUND[i] + AROUND[(i + 2) % 4].yx) * texel, 0.0).rgb);
		lo = min(lo, c); hi = max(hi, c);
	}
	mean /= 5.0;

	// Where this point was on screen last frame.
	vec4 before = G.reproject * vec4(vUv * 2.0 - 1.0, depth, 1.0);
	vec2 was = before.xy / before.w * 0.5 + 0.5 + G.jitter.xy;
	bool known = G.counts.w > 0.5 && before.w > 0.0 && all(greaterThan(was, vec2(0.0))) && all(lessThan(was, vec2(1.0)));

	vec3 history = squash(historyAt(was));
	// (A history that is not a number would never leave: such a pixel starts again from the new frame.)
	if (any(isnan(history)) || any(isinf(history))) { history = now; known = false; }
	history = clamp(history, lo, hi);
	// Trust the history less where the picture is sliding fast under it.
	float moved = length((was - vUv) / G.jitter.zw);
	float keep = known ? mix(0.88, 0.7, clamp(moved * 0.1, 0.0, 1.0)) : 0.0;
	// Where the new frame disagrees with the history even after clamping (something moved on its own: a fish, a blade
	// of kelp), believe the new frame.
	keep *= 1.0 - 0.6 * smoothstep(0.02, 0.12, length(history - now));
	// Upscaling: the scene may be smaller than this picture. Then few of this frame's samples fall on any one pixel, and
	// a pixel should take the new frame's word mostly when one did: how far is the nearest scene sample (they sit at
	// texel centres, moved by the jitter) from this pixel's centre?
	vec2 inScene = (vUv + G.jitter.xy) * G.screen.xy;
	vec2 off = (fract(inScene) - 0.5) * (G.jitter.zw * G.screen.xy);       // in pixels of the resolved picture
	float coarser = max(1.0 / (G.jitter.z * G.screen.x), 1.0);             // resolved pixels per scene pixel
	if (known && coarser > 1.02) keep = mix(keep, 0.97, clamp(dot(off, off) * 2.5, 0.0, 1.0) * min(1.0, (coarser - 1.0) * 3.0));
	vec3 blended = mix(now, history, keep);
	// Accumulation softens: give back a little of the contrast against the neighbourhood.
	blended += (blended - mean) * 0.1 * keep;
	// (Still within what the new frame shows here, and inside the compressed range: or the feedback would run away.)
	blended = clamp(blended, lo, min(hi, vec3(0.985)));
	outColor = vec4(expand(max(blended, vec3(0.0))), 1.0);
	if (G.planes.z == 6.0) outColor = vec4(expand(now), 1.0);
}
