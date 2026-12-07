#version 450
// The light meter. A camera sets its exposure from how bright the scene is on average; so does this: 64 samples of the
// frame, averaged as logarithms (so that one glint of sun does not decide it), written into a single texel. It is
// blended over the last frame's value with a small alpha, which is the meter easing toward the new reading the way an
// eye or an automatic camera adapts over a second or two.
//
//   uA: the frame (HDR, linear)
#include "common.glsl"
#include "post.glsl"

layout(location = 0) out vec4 outColor;

void main() {
	float sum = 0.0, weight = 0.0;
	for (int j = 0; j < 8; j++)
		for (int i = 0; i < 8; i++) {
			vec2 uv = (vec2(float(i), float(j)) + 0.5 + 0.4 * (hash31(float(i * 8 + j) + G.lens.w).xy - 0.5)) / 8.0;
			vec3 c = textureLod(uA, uv, 0.0).rgb;
			// Centre-weighted, as meters are.
			float w = 1.0 - 0.6 * length(uv - 0.5);
			sum += w * log(max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 1e-4));
			weight += w;
		}
	outColor = vec4(vec3(exp(sum / weight)), clamp(G.surge.w * 1.6, 0.01, 0.2));
}
