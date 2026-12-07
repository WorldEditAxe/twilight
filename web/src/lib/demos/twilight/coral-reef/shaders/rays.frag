#version 450
// The light in the water, and the shade in the corners: one pass at half resolution over the scene's depth.
//
// Volumetric light. The water scatters a little of the sunlight passing through it toward the eye. March from the eye
// to whatever the pixel shows; at each step ask the sun's shadow map whether sunlight reaches that point at all (it does
// not under a kelp canopy or behind a bommie), and the wave pattern how concentrated it is there. The sum is beams
// of light with the reef's and the kelp's shadows cut out of them.
//
// Ambient occlusion and contact shadows. From the depth alone: how much of the hemisphere over each point is blocked
// by what is near it on screen, and whether something within a hand's width stands between it and the sun (which the
// shadow map, at 4 cm a texel, is too coarse to know).
//
//   uA: the scene's depth    uB: the beams' pattern (caustics of the long waves alone, tiling)
//   uC: the sun's shadow map of the reef    uD: its shadow map of the kelp, redrawn every frame
#include "common.glsl"
#include "post.glsl"

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;       // rgb: light scattered toward the eye, a: how open the point is (occlusion)

vec3 worldAt(vec2 uv) {
	vec4 p = G.invViewProj * vec4(uv * 2.0 - 1.0, textureLod(uA, uv, 0.0).r, 1.0);
	return p.xyz / p.w;
}

float sunReaches(vec3 p) {
	vec4 s = G.sunViewProj * vec4(p, 1.0);
	vec2 uv = s.xy * 0.5 + 0.5;
	if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 1.0;
	return step(s.z - 0.002, min(textureLod(uC, uv, 0.0).r, textureLod(uD, uv, 0.0).r));
}

void main() {
	float depth = textureLod(uA, vUv, 0.0).r;
	vec3 ro = G.camera.xyz;
	vec3 world = worldAt(vUv);
	vec3 to = world - ro;
	float distance_ = length(to);
	vec3 rd = to / distance_;
	float noise = dither(gl_FragCoord.xy);

	// -- volumetric light -------------------------------------------------------------------------------------------
	// The integral of the sun's light scattered once toward the eye: at each step, what is left of the sun at that depth,
	// whether anything shades the point (both shadow maps), how the waves have gathered the light there, how much of it
	// the water sends this way (the phase function: strongly forward, so the beams blaze looking up-sun and are faint
	// across it), and what the water between takes on the way to the eye.
	const float FAR = 36.0;
	float reach = min(distance_, FAR);
	if (rd.y > 0.0) reach = min(reach, -ro.y / rd.y);
	// (Few steps, each at a different place in every pixel and frame: the composite's blur makes up the difference.)
	int steps = G.surge.z > 0.5 ? 10 : 8;
	float stride = reach / float(steps);
	float s = stride * noise;
	vec3 sum = vec3(0.0);
	for (int i = 0; i < steps; i++) {
		vec3 p = ro + rd * s;
		// The beams lean with the sun, so their pattern is the surface's, slid along the rays (causticUv). Two copies of
		// it at different sizes, drifting apart: beams of many widths that never repeat; blurred out with depth.
		vec2 uv = causticUv(p);
		float beam = textureLod(uB, uv * 0.61 + vec2(0.013, 0.007) * TIME, 0.0).r * textureLod(uB, uv * 0.23 - vec2(0.004, 0.009) * TIME, 0.0).r;
		// Rays: dark water between narrow bright beams, crisp near the surface and merging slowly with depth.
		beam = mix(1.0, 0.06 + 3.2 * smoothstep(0.7, 3.2, beam), exp(0.035 * p.y));
		sum += sunAt(p.y) * exp(-EXTINCTION * s) * beam * sunReaches(p);
		s += stride;
	}
	// (BEAMS: what single scattering leaves out. Light scattered forward out of a beam mostly stays in it, so a beam
	// is several times brighter than its first scattering alone.)
	const float BEAMS = 10.0;
	vec3 light = sum * stride * SCATTER * waterPhase(dot(rd, G.sun.xyz)) * BEAMS;
	// Beyond the march, open water: the same integral in closed form, unshaded.
	if (distance_ > FAR && !(rd.y > 0.0 && -ro.y / rd.y < FAR)) light += directInscatter(ro, rd, FAR, min(distance_, 400.0)) * BEAMS;

	// -- occlusion ----------------------------------------------------------------------------------------------------
	float open = 1.0;
	if (depth < 1.0 && distance_ < 30.0) {
		// The surface's normal, from how the depth changes across the screen (the shorter of the two differences each
		// way, so that an edge does not bend it).
		vec2 px = 2.0 * G.screen.zw;
		vec3 dx1 = worldAt(vUv + vec2(px.x, 0.0)) - world, dx0 = world - worldAt(vUv - vec2(px.x, 0.0));
		vec3 dy1 = worldAt(vUv + vec2(0.0, px.y)) - world, dy0 = world - worldAt(vUv - vec2(0.0, px.y));
		vec3 dx = dot(dx1, dx1) < dot(dx0, dx0) ? dx1 : dx0, dy = dot(dy1, dy1) < dot(dy0, dy0) ? dy1 : dy0;
		vec3 n = normalize(cross(dy, dx));
		if (dot(n, rd) > 0.0) n = -n;

		// Ambient occlusion: taps on a spiral around the pixel, out to what 0.6 m covers at this distance.
		const int TAPS = 6;
		const float RADIUS = 0.6;
		float spin = noise * 6.2831853;
		float pixels = RADIUS / distance_ * 0.9;                // in uv, about: the projection's scale is near 1
		float blocked = 0.0;
		for (int i = 0; i < TAPS; i++) {
			float r = (float(i) + 0.5) / float(TAPS);
			float a = spin + float(i) * 2.39996;
			vec3 q = worldAt(vUv + vec2(cos(a), sin(a) * G.screen.x * G.screen.w) * r * pixels) - world;
			float d2 = dot(q, q);
			// A neighbour blocks by how far it rises above the tangent plane, less the further it is.
			blocked += max(dot(n, q) / sqrt(d2 + 1e-6) - 0.12, 0.0) / (1.0 + d2 / (RADIUS * RADIUS) * 3.0);
		}
		float ao = clamp(1.0 - 1.9 * blocked / float(TAPS), 0.0, 1.0);

		// Contact shadow: a short walk toward the sun through the depth buffer.
		float contact = 1.0;
		vec3 from = world + n * 0.01;
		for (int i = 1; i <= 5; i++) {
			vec3 q = from + G.sun.xyz * (0.045 * float(i) * (0.6 + 0.8 * noise));
			vec4 clip = G.viewProj * vec4(q, 1.0);
			vec2 uv = clip.xy / clip.w * 0.5 + 0.5;
			float behind = viewDepth(clip.z / clip.w) - viewDepth(textureLod(uA, uv, 0.0).r);
			if (behind > 0.012 && behind < 0.12) { contact = 0.7; break; }
		}
		// Both matter less with distance, where the water's own light takes over the picture.
		open = mix(1.0, (0.35 + 0.65 * ao) * contact, exp(-distance_ * 0.09));
	}
	outColor = vec4(light, open);
}
