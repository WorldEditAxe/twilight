#version 450
// The last pass, into the swapchain: put the image together as a camera would record it.
//
//   uA: the scene (HDR, linear, anti-aliased)   uB: bloom   uC: the light in the water (a: occlusion)
//   uD: the out-of-focus scene (a: how blurred)   uE: the light meter's reading
#include "common.glsl"
#include "post.glsl"

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

/**
 * AgX (Troy Sobotka), in Benjamin Wrensch's compact form: the scene's light is taken into a wide, desaturated working
 * space, laid out on a logarithmic scale of 16.5 stops, and bent through a sigmoid. Bright colours lose saturation
 * gradually toward white instead of clipping one channel at a time, which is what makes a rendered highlight look
 * digital.
 */
vec3 agx(vec3 color) {
	const mat3 toAgx = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051,
		0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
	const mat3 fromAgx = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438,
		-0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
	const float LOW = -12.47393, HIGH = 4.026069;
	vec3 x = clamp((log2(max(toAgx * color, vec3(1e-10))) - LOW) / (HIGH - LOW), 0.0, 1.0);
	vec3 x2 = x * x, x4 = x2 * x2;
	x = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
	// The look ("punchy"): more contrast and more colour than the neutral curve, for sun on a tropical reef.
	x = pow(max(x, vec3(0.0)), vec3(1.2));
	float luma = dot(x, vec3(0.2126, 0.7152, 0.0722));
	x = luma + 1.5 * (x - luma);
	// Back to display primaries, as linear light.
	return pow(max(fromAgx * x, vec3(0.0)), vec3(2.2));
}

vec3 scene(vec2 uv) {
	vec3 sharp = textureLod(uA, uv, 0.0).rgb;
	if (G.lens.y <= 0.0) return sharp;
	vec4 soft = textureLod(uD, uv, 0.0);
	return mix(sharp, soft.rgb, smoothstep(0.08, 0.5, soft.a));
}

void main() {
	vec2 centred = vUv - 0.5;
	float r2 = dot(centred, centred);
	// A dome port bends red and blue apart toward the corners.
	vec2 fringe = centred * r2 * 0.0012;
	vec3 color = vec3(scene(vUv + fringe).r, scene(vUv).g, scene(vUv - fringe).b);

	// The half-size pass (rays.frag) was dithered: four taps average the dither away. Its alpha is the occlusion of
	// corners and contacts, which dims the surface; its colour is the light in the water, which is added in front.
	vec2 texel = G.screen.zw;
	vec4 volume = 0.25 * (textureLod(uC, vUv + texel * vec2(-1.0, -1.0), 0.0) + textureLod(uC, vUv + texel * vec2(1.0, -1.0), 0.0) +
		textureLod(uC, vUv + texel * vec2(-1.0, 1.0), 0.0) + textureLod(uC, vUv + texel * vec2(1.0, 1.0), 0.0));
	color = color * volume.a + volume.rgb;
	color += textureLod(uB, vUv, 0.0).rgb * 0.055;
	// Clarity: a little of the difference between the picture and a blurred copy of it (the out-of-focus image serves),
	// which gives mid-sized shapes their edges back after the water and the anti-aliasing have softened them.
	if (G.lens.y > 0.0) {
		vec4 soft = textureLod(uD, vUv, 0.0);
		color += (color - (soft.rgb * volume.a + volume.rgb)) * 0.12 * (1.0 - smoothstep(0.08, 0.5, soft.a));
		color = max(color, vec3(0.0));
	}

	// Exposure, from the light meter (meter.frag): the scene's average is put at middle grey, within the limits of what
	// a camera would do (a dark scene stays a little dark, a bright one a little bright).
	float average = clamp(textureLod(uE, vec2(0.5), 0.0).r, 0.02, 8.0);
	color *= G.lens.z * 0.27 / pow(average, 0.85);
	// White balance: a camera under water is set a little warm, which gives back a part of the red the water took.
	color *= vec3(1.34, 1.0, 0.90);
	color *= 1.0 - 0.9 * r2 * (0.6 + r2);                                   // vignette
	color = clamp(agx(color), 0.0, 1.0);

	if (G.planes.z == 1.0) color = textureLod(uC, vUv, 0.0).rgb * 4.0;
	if (G.planes.z == 5.0) color = textureLod(uC, vUv, 0.0).aaa;
	if (G.planes.z == 2.0) color = textureLod(uB, vUv, 0.0).rgb * 0.2;
	color = pow(color, vec3(1.0 / 2.2));                                     // the swapchain is not sRGB: encode here
	color += (hash12(gl_FragCoord.xy + mod(G.lens.w, 97.0) * 7.3) - 0.5) / 255.0 * 1.6;   // dither away banding in the blue
	outColor = vec4(color, 1.0);
}
