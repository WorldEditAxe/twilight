#version 450
// The mist, at half the scene's size: for every other pixel the eye ray is marched through the light volume, and what
// comes out is the light the mist adds (rgb) and how much of the scene behind it still shows (a). Mist has no fine
// detail, so a quarter of the pixels is enough; the lighting pass lays it over the scene (choosing, at edges, the
// samples that lie at the pixel's own distance), and temporal anti-aliasing smooths the march's dither.
#include "common.glsl"

layout(set = 1, binding = 0) uniform sampler2D uDepth;
layout(set = 1, binding = 1) uniform sampler3D uFog;

/** The depth buffer at uv as its nearest-texel sampler reads it (the texel uv falls in, clamped to the edge), fetched
 *  directly: the same value, without the work a sampled read costs here. */
float depthAt(vec2 uv) { return texelFetch(uDepth, ivec2(clamp(uv * G.screen.xy, vec2(0.0), G.screen.xy - 1.0)), 0).r; }

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outMist;

const float SCATTER = 0.013;      // how much of the light passing through a metre of mist turns towards the eye

/** Mist per metre at p: thin in the street, thickening into the cloud the towers disappear in. */
float density(vec3 p) { return G.fogMin.w * (1.0 + 2.2 * smoothstep(18.0, 110.0, p.y)); }

vec3 glowAt(vec3 p) {
	vec3 q = (p - G.fogMin.xyz) * G.fogInvSize.xyz;
	vec3 inside = smoothstep(vec3(0.0), vec3(0.04), q) * smoothstep(vec3(0.0), vec3(0.04), 1.0 - q);
	return mix(G.fogAmbient.rgb, textureLod(uFog, q, 0.0).rgb * G.dayAmbient.w, inside.x * inside.y * inside.z);
}

/** A moving spot light's light at p (headlights, a searchlight): what makes their beams show. */
vec3 beam(int i, vec3 p) {
	vec3 d = G.dynPos[i].xyz - p;
	float dist2 = dot(d, d), range = G.dynPos[i].w;
	if (range <= 0.0 || dist2 > range * range) return vec3(0.0);
	vec3 l = d * inversesqrt(max(dist2, 1e-4));
	float cone = smoothstep(G.dynColor[i].w, mix(G.dynColor[i].w, 1.0, 0.35), dot(-l, G.dynDir[i].xyz));
	float window = sq(saturate(1.0 - sq(dist2 / (range * range))));
	return G.dynColor[i].rgb * cone * window / (dist2 + 0.3);
}

void main() {
	float depth = depthAt(vUv);
	vec3 eye = G.camPos.xyz, p = worldAt(vUv, max(depth, 1e-5));
	float dist = depth <= 0.0 ? 400.0 : length(p - eye);
	vec3 v = normalize(eye - p);
	float noise = ign(gl_FragCoord.xy);
	int steps = int(G.quality.y);
	float reach = min(dist, 160.0);
	vec3 scattered = vec3(0.0);
	float through = 1.0;
	// There is no mist indoors: neither in the room the eye is in, nor in the room it looks into through a window.
	int home = interiorAt(eye), there = depth > 0.0 ? interiorAt(p + v * 0.05) : -1;
	for (int i = 0; i < steps; i++) {
		// (steps bunch up near the eye, where the detail is)
		float s0 = sq(float(i) / float(steps)), s1 = sq((float(i) + 1.0) / float(steps));
		float at = mix(s0, s1, noise) * reach, len = (s1 - s0) * reach;
		vec3 q = eye - v * at;
		if (within(home, q) || within(there, q)) continue;
		vec3 light = glowAt(q) + G.dayAmbient.rgb * 0.9;
		for (int k = 0; k < 4; k++) light += beam(k, q) * 3.0;
		float segment = exp(-density(q) * len);
		scattered += through * (1.0 - segment) * light * SCATTER;
		through *= segment;
	}
	if (dist > reach) {
		// What lies beyond the march: the towers fade into the city's glow.
		float rest = exp(-density(eye - v * dist) * (dist - reach) * 0.7);
		scattered += through * (1.0 - rest) * (G.fogAmbient.rgb + G.dayAmbient.rgb * 0.9) * SCATTER;
		through *= rest;
	}
	outMist = vec4(scattered, through);
}
