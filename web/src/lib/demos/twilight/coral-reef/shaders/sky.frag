#version 450
// Everything behind the reef: open water, and above, the surface seen from below.
//
// Looking up, a diver sees the whole sky squeezed into a cone 97 degrees wide (Snell's window): light entering the
// water is bent toward the vertical, so no ray from the air arrives at more than 48.6 degrees from it. Outside the
// window the surface is a mirror (total internal reflection) showing the dark water below.
#include "common.glsl"
#include "scene.glsl"

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

/** The slope of the waves at a point of the surface. */
vec2 waveSlope(vec2 p) {
	float t = TIME;
	vec2 a = texture(uDetail, p * 0.031 + vec2(0.010, 0.006) * t).ra - 0.5;
	vec2 b = texture(uDetail, p * 0.083 - vec2(0.013, -0.009) * t).ar - 0.5;
	vec2 c = texture(uDetail, p * 0.23 + vec2(-0.021, 0.017) * t).ra - 0.5;
	vec2 d = texture(uDetail, p * 0.61 + vec2(0.031, 0.023) * t).ar - 0.5;
	return a * 0.16 + b * 0.16 + c * 0.14 + d * 0.10;
}

vec3 skyColor(vec3 d) {
	float up = clamp(d.y, 0.0, 1.0);
	vec3 sky = mix(vec3(0.60, 0.78, 0.98), vec3(0.10, 0.30, 0.78), pow(up, 0.6)) * 4.5;
	// Fair-weather clouds, drifting: the noise texture on a plane far overhead.
	vec2 q = d.xz / max(d.y, 0.08) * 0.05 + vec2(0.0016, 0.0007) * TIME;
	float cloud = texture(uDetail, q).r * 0.65 + texture(uDetail, q * 2.7).a * 0.35;
	cloud = smoothstep(0.52, 0.72, cloud) * smoothstep(0.02, 0.25, d.y);
	sky = mix(sky, vec3(7.5, 7.6, 7.8), cloud * 0.85);
	float s = max(dot(d, G.sunAir.xyz), 0.0);
	// The sun's disc, its aureole, and the haze around it.
	sky += vec3(1.0, 0.93, 0.80) * (1200.0 * smoothstep(0.9988, 0.9996, s) + 60.0 * pow(s, 400.0) + 6.0 * pow(s, 30.0) + 1.2 * pow(s, 5.0));
	return sky * G.sun.w;
}

/**
 * What the underside of the surface mirrors, looking from `from` along `d` (which goes down): a screen-space
 * reflection. The ray is marched through last frame's depth buffer (this frame's is still being drawn) until it passes
 * behind something; that pixel of last frame's picture is the reflection. Where the ray leaves the screen, or finds
 * nothing, the mirror shows deep water.
 */
vec3 mirrorOfReef(vec3 from, vec3 d) {
	vec3 deep = inscatter(from, d, 60.0);
	if (G.counts.w < 0.5) return deep;                          // no last frame yet
	vec3 q = from;
	float stride = 0.4 * (0.6 + 0.8 * dither(gl_FragCoord.xy));
	for (int i = 0; i < 14; i++) {
		q += d * stride;
		stride *= 1.3;
		vec4 clip = G.viewProj * vec4(q, 1.0);
		if (clip.w <= 0.0) break;
		vec4 before = G.reproject * vec4(clip.xyz / clip.w, 1.0);
		if (before.w <= 0.0) break;
		vec3 ndc = before.xyz / before.w;
		vec2 uv = ndc.xy * 0.5 + 0.5;
		if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
		float there = textureLod(uPreviousDepth, uv, 0.0).r;
		float behind = viewDepth(ndc.z) - viewDepth(there);
		if (there < 1.0 && behind > 0.0 && behind < 1.0 + stride * 1.5) {
			// Fade out toward the edges of the screen, where there is nothing more to mirror.
			vec2 border = smoothstep(vec2(0.0), vec2(0.1), uv) * smoothstep(vec2(1.0), vec2(0.9), uv);
			// The light has further to go: from the reef up to the surface before it comes down to the eye.
			vec3 reef = textureLod(uHistory, uv, 0.0).rgb * transmittance(distance(from, q) * 0.5);
			return mix(deep, max(reef, deep * 0.6), border.x * border.y * 0.85);
		}
	}
	return deep;
}

void main() {
	vec4 far = G.invViewProj * vec4(vUv * 2.0 - 1.0, 1.0, 1.0);
	vec3 ro = G.camera.xyz;
	vec3 rd = normalize(far.xyz / far.w - ro);
	vec3 color;
	if (rd.y > 0.002) {
		float dist = -ro.y / rd.y;
		vec3 hit = ro + rd * dist;
		// Waves blur into a flat sheet with distance (and the texture's mip levels do the same).
		vec2 slope = waveSlope(hit.xz) * (1.0 / (1.0 + dist * 0.012));
		vec3 n = normalize(vec3(slope.x, -1.0, slope.y));           // the surface's normal on our side: down
		vec3 refracted = refract(rd, n, 1.333);
		vec3 mirrored = reflect(rd, n);
		vec3 surface;
		if (dot(refracted, refracted) > 0.0) {
			// Inside the window. Schlick's reflectance with the angle on the air side.
			float cosAir = max(refracted.y, 0.0);
			float fresnel = 0.02 + 0.98 * pow(1.0 - cosAir, 5.0);
			// (Deep inside the window the mirror image is a few percent of the light: not worth tracing.)
			vec3 mirror = fresnel > 0.06 ? mirrorOfReef(hit, mirrored) : inscatter(hit, mirrored, 60.0);
			surface = mix(skyColor(refracted), mirror, fresnel);
		} else {
			// Outside the window the surface is a perfect mirror (total internal reflection), rippled by the waves.
			surface = mirrorOfReef(hit, mirrored);
		}
		color = surface * transmittance(dist) + ambientInscatter(ro, rd, dist);
	} else {
		color = ambientInscatter(ro, rd, 400.0);
	}
	outColor = vec4(color, 1.0);
}
