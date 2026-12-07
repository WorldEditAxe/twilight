#version 450
// The lighting pass: one full-screen triangle that turns the geometry buffers into the lit street.
//
//   lights      hundreds of signs, lamps and windows. The street is cut into 2 m cells; each cell lists the lights that
//               reach it (built once on the CPU: the signs do not move), so a pixel only loops over a few (clustered shading).
//   glow        beyond a light's reach its light is not lost: it is in the light volume, a 3D texture of how much light
//               passes through each cubic metre of the street. Surfaces take their ambient light from it, the fog its colour.
//   reflections the wet ground mirrors the street: a second view, drawn upside down (planar reflection), looked up
//               through the rippled normal. Everything else that shines (glass, tile, wet paint) traces a ray through
//               the depth buffer (screen-space reflection) into last frame's picture, and falls back on the light volume.
//   fog         laid over the result: the mist is marched in its own half-size pass (fog.frag).
#include "common.glsl"

layout(set = 1, binding = 0) uniform sampler2D uAlbedo;
layout(set = 1, binding = 1) uniform sampler2D uNormal;
layout(set = 1, binding = 2) uniform sampler2D uEmissive;
layout(set = 1, binding = 3) uniform sampler2D uDepth;
layout(set = 1, binding = 4) uniform sampler2D uHistory;
layout(set = 1, binding = 5) uniform sampler2D uPlanar;
layout(set = 1, binding = 6) uniform sampler3D uFog;
layout(set = 1, binding = 7) uniform sampler3D uFogFar;
layout(set = 1, binding = 8) uniform sampler2D uNoise;
layout(set = 1, binding = 9, std430) readonly buffer Cells { uint cells[]; };
layout(set = 1, binding = 10, std430) readonly buffer Lights { vec4 lights[]; };
layout(set = 1, binding = 11) uniform sampler2D uMist;
layout(set = 1, binding = 12) uniform sampler2D uShadow;

/** The near plane of the lamps' shadow maps (as in neon.ts). */
const float SHADOW_NEAR = 0.45;

/** The depth buffer at uv as its nearest-texel sampler reads it (the texel uv falls in, clamped to the edge), fetched
 *  directly: the same value, without the work a sampled read costs here. */
float depthAt(vec2 uv) { return texelFetch(uDepth, ivec2(clamp(uv * G.screen.xy, vec2(0.0), G.screen.xy - 1.0)), 0).r; }

layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

// -- surfaces ---------------------------------------------------------------------------------------------------------

float ggx(float nh, float a) { float a2 = a * a, d = nh * nh * (a2 - 1.0) + 1.0; return a2 / (PI * d * d); }
float visibility(float nv, float nl, float a) { float k = a * 0.5; return 0.25 / ((nv * (1.0 - k) + k) * (nl * (1.0 - k) + k)); }
vec3 fresnel(vec3 f0, float vh) { return f0 + (1.0 - f0) * pow(1.0 - vh, 5.0); }

/** Light arriving along l with colour `radiance`, leaving towards v: Lambert plus GGX. `wide` widens the highlight for
 *  a source that is not a point. */
vec3 shade(vec3 n, vec3 v, vec3 l, vec3 radiance, vec3 albedo, vec3 f0, float roughness, float metallic, float wide, float gloss) {
	float nl = saturate(dot(n, l));
	if (nl <= 0.0) return vec3(0.0);
	vec3 h = normalize(v + l);
	float nv = max(dot(n, v), 1e-3), nh = saturate(dot(n, h)), vh = saturate(dot(v, h));
	float a = clamp(roughness * roughness + wide, 0.004, 1.0);
	vec3 f = fresnel(f0, vh);
	vec3 specular = f * ggx(nh, a) * visibility(nv, nl, a) * gloss;
	return (albedo * (1.0 - metallic) * (1.0 - f) / PI + specular) * radiance * nl;
}

// -- the light volume --------------------------------------------------------------------------------------------------

vec3 volumeUv(vec3 p) { return (p - G.fogMin.xyz) * G.fogInvSize.xyz; }
/** How much light passes through p from all the street's lights (`far`: only those too far to be looped over). */
vec3 glowAt(vec3 p, bool far) {
	vec3 q = volumeUv(p);
	vec3 inside = smoothstep(vec3(0.0), vec3(0.04), q) * smoothstep(vec3(0.0), vec3(0.04), 1.0 - q);
	float w = inside.x * inside.y * inside.z;
	vec3 c = far ? textureLod(uFogFar, q, 0.0).rgb : textureLod(uFog, q, 0.0).rgb;
	return mix(G.fogAmbient.rgb, c * G.dayAmbient.w, w);
}

/** The sky over the city: low cloud lit from below, the glow thickest at the horizon. */
vec3 sky(vec3 d) {
	float t = G.camPos.w;
	vec2 p = d.xz / max(d.y + 0.25, 0.08);
	float cloud = texture(uNoise, p * 0.035 + t * 0.0016).r * 0.6 + texture(uNoise, p * 0.09 - t * 0.0022).r * 0.3 + texture(uNoise, p * 0.23).g * 0.1;
	float horizon = exp(-max(d.y, 0.0) * 3.2);
	vec3 warm = vec3(0.95, 0.42, 0.50), cool = vec3(0.22, 0.30, 0.62);
	vec3 base = mix(cool * 0.05, warm * 0.16, horizon) * (1.0 - G.sunDir.w);
	// The cloud's underside takes the colour of the district below it: magenta over the alley, amber further off.
	vec3 lit = mix(vec3(1.0, 0.35, 0.6), vec3(1.0, 0.6, 0.3), texture(uNoise, p * 0.012 + 0.3).g);
	return base * (0.4 + 1.2 * smoothstep(0.3, 0.7, cloud)) + lit * 0.09 * smoothstep(0.42, 0.8, cloud) * (1.0 - G.sunDir.w) + G.fogAmbient.rgb * 0.02
		// By day: a ceiling of rain cloud, lighter where it is thin, and a pale stain where the sun (or the moon) is behind it.
		+ G.dayAmbient.rgb * (0.55 + 0.5 * cloud + 0.25 * max(d.y, 0.0)) * 0.9
		+ mix(vec3(0.5, 0.6, 0.9) * 0.05, G.dayAmbient.rgb * 1.6 + vec3(0.5, 0.25, 0.1) * G.sunDir.w, G.sunDir.w) * pow(max(dot(d, G.sunDir.xyz), 0.0), 24.0) * (0.4 + 0.6 * cloud);
}

// -- reflections -------------------------------------------------------------------------------------------------------

/** Last frame's picture where the world point p was. a: 0 when it was off screen. */
vec4 lastFrame(vec3 p) {
	vec4 c = G.prevViewProj * vec4(p, 1.0);
	vec2 uv = c.xy / c.w * 0.5 + 0.5;
	vec2 edge = smoothstep(vec2(0.0), vec2(0.06), uv) * smoothstep(vec2(0.0), vec2(0.06), 1.0 - uv);
	float ok = c.w > 0.0 ? edge.x * edge.y * G.jitter.w : 0.0;
	return vec4(textureLod(uHistory, uv, 0.0).rgb, ok);
}

/** Marches from p along r through the depth buffer. Returns the colour seen and how sure the hit is. */
vec4 traceScreen(vec3 p, vec3 r, float noise) {
	int steps = int(G.quality.x);
	if (steps == 0) return vec4(0.0);
	float reach = 14.0, stepLength = reach / float(steps) * 0.35, travelled = stepLength * (0.3 + noise);
	// (a point's clip position is linear along the ray: where it starts and how it moves per metre, then no matrix per step)
	vec4 cp = G.viewProj * vec4(p, 1.0), cr = G.viewProj * vec4(r, 0.0);
	float last = 0.0;
	for (int i = 0; i < steps; i++) {
		vec4 c = cp + cr * travelled;
		if (c.w <= 0.0) break;
		vec3 ndc = c.xyz / c.w;
		vec2 uv = ndc.xy * 0.5 + 0.5;
		if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
		float scene = viewZ(depthAt(uv)), ray = viewZ(ndc.z);
		float behind = ray - scene;
		if (behind > 0.0) {
			if (behind > 0.6 + travelled * 0.12) { last = travelled; travelled += stepLength; stepLength *= 1.25; continue; }   // passing behind something thin
			// Close in on the surface between the last two steps.
			float a = last, b = travelled;
			for (int k = 0; k < 3; k++) {
				float m = (a + b) * 0.5;
				vec4 cm = cp + cr * m;
				vec3 nm = cm.xyz / cm.w;
				if (viewZ(nm.z) > viewZ(depthAt(nm.xy * 0.5 + 0.5))) b = m; else a = m;
			}
			vec4 seen = lastFrame(p + r * b);
			return vec4(seen.rgb, seen.a * smoothstep(reach, reach * 0.6, travelled));
		}
		last = travelled;
		travelled += stepLength;
		stepLength *= 1.25;
	}
	return vec4(0.0);
}

/** How much of the sky over a point of a shop's floor the fittings standing on it hide (shelves, counters, fridges:
 *  boxes, G.solids). Each is a wall of its height seen across the gap: the higher and nearer, the more it hides,
 *  times the share of the horizon its footprint spans. Analytic, so it is smooth: no noise to average away. */
float contactShadow(vec3 p) {
	float open = 1.0;
	for (int i = 0; i < 24; i++) {
		vec4 a = G.solids[i * 2], b = G.solids[i * 2 + 1];
		if (a.w < 0.5) break;
		float h = b.y - p.y;
		vec2 c = clamp(p.xz, a.xz, b.xz), toBox = c - p.xz;
		float d = length(toBox);
		if (h <= 0.0 || d > 1.6) continue;
		float elevation = 1.0 - d / sqrt(d * d + h * h);
		// The span of the footprint across the line to it, seen from p.
		vec2 dir = d > 1e-3 ? toBox / d : vec2(1.0, 0.0), side = vec2(-dir.y, dir.x);
		float lo = 1e3, hi = -1e3;
		for (int k = 0; k < 4; k++) {
			vec2 corner = vec2(k & 1, k >> 1) * (b.xz - a.xz) + a.xz - p.xz;
			float s = atan(dot(corner, side), max(dot(corner, dir), 0.02));
			lo = min(lo, s);
			hi = max(hi, s);
		}
		// (half the sky at the foot of a wall; the lamps overhead keep the open floor lit, so the dark gathers close in)
		float hidden = 0.3 * elevation + 0.7 * exp(-d / 0.16);
		open *= 1.0 - 0.72 * hidden * saturate((hi - lo) / PI) * smoothstep(1.6, 1.0, d);
	}
	return open;
}

/** A moving spot light's contribution at p (headlights, the train, a searchlight), without the surface. */
vec3 spot(int i, vec3 p, out vec3 l) {
	vec3 d = G.dynPos[i].xyz - p;
	float dist2 = dot(d, d), range = G.dynPos[i].w;
	l = d * inversesqrt(max(dist2, 1e-4));
	if (range <= 0.0 || dist2 > range * range) return vec3(0.0);
	float cone = smoothstep(G.dynColor[i].w, mix(G.dynColor[i].w, 1.0, 0.35), dot(-l, G.dynDir[i].xyz));
	float window = sq(saturate(1.0 - sq(dist2 / (range * range))));
	return G.dynColor[i].rgb * cone * window / (dist2 + 0.3);
}

void main() {
	vec2 uv = vUv;
	// (this pass is the size of the geometry buffers: its pixel is their texel)
	ivec2 pixel = ivec2(gl_FragCoord.xy);
	float depth = texelFetch(uDepth, pixel, 0).r;
	vec3 eye = G.camPos.xyz;
	vec3 p = worldAt(uv, max(depth, 1e-5));      // (the sky is infinitely far: any point on its ray gives the direction)
	vec3 toEye = eye - p;
	float dist = length(toEye);
	vec3 v = toEye / dist;
	float noise = ign(gl_FragCoord.xy);
	vec3 color;

	// (the sky is looked up once: it is the colour here and, at the end, the glow over the mist)
	vec3 skyHere = depth <= 0.0 ? sky(-v) : vec3(0.0);
	if (depth <= 0.0) {
		color = skyHere;
		dist = 400.0;
		p = eye - v * dist;
	} else {
		vec4 ga = texelFetch(uAlbedo, pixel, 0), gn = texelFetch(uNormal, pixel, 0), ge = texelFetch(uEmissive, pixel, 0);
		vec3 albedo = ga.rgb, n = normalize(gn.xyz);
		float metallic = ga.a, roughness = gn.a, ao = ge.a;
		vec3 f0 = mix(vec3(0.04), albedo, metallic);
		if (G.params.w == 7.0) { outColor = vec4(v * 0.5 + 0.5, 1.0) * 0.3; return; }
		if (G.params.w == 8.0) { outColor = vec4(fract(p * 0.5), 1.0) * 0.3; return; }
		if (G.params.w == 9.0) { outColor = vec4(vec3(roughness, max(dot(n, v), 0.0), 0.0), 1.0) * 0.3; return; }
		float nv = max(dot(n, v), 1e-3);
		int room = interiorAt(p);
		bool inside = room >= 0;
		// (the three old shops keep a floor of ambient light of their own; every other room is lit by its lamps alone)
		float keeps = inside ? G.inside[room * 2].w : 0.0;
		vec4 clipP = G.viewProj * vec4(p, 1.0);        // (where p is on screen: the marches below step from it)

		// Ambient occlusion from the depth buffer: how much of the hemisphere over p is filled by what is nearby.
		if (G.quality.z > 0.5 && dist < 40.0 && G.params.w != 21.0) {
			float occluded = 0.0;
			vec3 tangent = normalize(cross(n, abs(n.y) > 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0))), bitangent = cross(n, tangent);
			for (int i = 0; i < 4; i++) {
				float a = (float(i) + noise) * 2.399963, r = sqrt((float(i) + 0.5) / 4.0);
				vec3 dir = normalize(tangent * cos(a) * r + bitangent * sin(a) * r + n * sqrt(1.0 - r * r) * 0.9 + n * 0.15);
				// (two near taps for the crease where things meet, two far ones for the corner of a room)
				vec4 c = clipP + G.viewProj * vec4(dir * (i < 2 ? 0.05 + 0.12 * fract(noise * 7.0 + float(i) * 0.37) : 0.2 + 0.5 * fract(noise * 7.0 + float(i) * 0.37)), 0.0);
				vec3 ndc = c.xyz / c.w;
				float scene = viewZ(depthAt(ndc.xy * 0.5 + 0.5)), ray = viewZ(ndc.z);
				occluded += step(scene + 0.02, ray) * smoothstep(1.0, 0.3, ray - scene);
			}
			ao *= 1.0 - (inside ? 0.88 : 0.75) * occluded / 4.0;
		}

		color = ge.rgb * G.dayAmbient.w;
		// Daylight: the whole overcast sky is the lamp, brightest from straight up; under a roof only what comes in sideways.
		color += albedo * (1.0 - metallic) * G.dayAmbient.rgb * (0.3 + 0.7 * (n.y * 0.5 + 0.5)) * ao * (inside ? 0.1 : 1.0) * 0.55;
		// The street's glow (the far lights, and a share of the near ones bounced around).
		vec3 glow = glowAt(p + n * 0.55, true) + glowAt(p + n * 0.55, false) * 0.25;
		// (indoors, light bounces between four walls: a floor of ambient light the street does not have)
		// (walls keep most of the street's glow out; what comes in comes through the windows)
		if (inside) glow = glow * mix(0.3, 1.0, keeps) + vec3(0.5, 0.45, 0.4) * keeps;
		color += albedo * (1.0 - metallic) * glow * 0.16 * ao;

		// A shop's floor: the fittings ground themselves (see contactShadow); its lamps are not marched through the depth.
		bool shopFloor = n.y > 0.7 && keeps > 0.5;
		float grounded = shopFloor ? contactShadow(p) : 1.0;
		color *= grounded;                         // (the ambient light, so far)
		// The lights of this cell.
		float unshadowed = 1.0;
		vec3 g = (p - G.gridMin.xyz) / G.gridMin.w;
		if (all(greaterThanEqual(g, vec3(0.0))) && all(lessThan(g, G.gridDim.xyz)) && G.params.w != 20.0) {
			ivec3 ci = ivec3(g);
			int cell = (ci.z * int(G.gridDim.y) + ci.y) * int(G.gridDim.x) + ci.x;
			uint first = cells[cell * 2], count = cells[cell * 2 + 1];
			float gloss = smoothstep(0.12, 0.42, roughness);       // mirrors show the signs themselves, not highlights of them
			vec4 clipLifted = clipP + G.viewProj * vec4(n * 0.04, 0.0);
			for (uint k = 0u; k < count; k++) {
				uint li = (first + k) * 5u;
				// (the rest of a light is read only once it is known to reach p)
				vec4 posRadius = lights[li];
				vec3 d = posRadius.xyz - p;
				float d2 = dot(d, d), r2 = posRadius.w * posRadius.w;
				if (d2 >= r2) continue;
				vec4 colorSize = lights[li + 1u], dirCone = lights[li + 2u], extra = lights[li + 3u], kept = lights[li + 4u];
				// A room's lamp lights its room (and what its windows look out on), not the rooms beside it and above:
				// its light ends at the room's box (near corner in `kept`, far corner in kept.w and extra.zw).
				if (kept.w > kept.x && (any(lessThan(p, kept.xyz)) || any(greaterThan(p, vec3(kept.w, extra.zw))))) continue;
				vec3 l = d * inversesqrt(max(d2, 1e-4));
				float window = sq(1.0 - sq(d2 / r2));
				float size = colorSize.a;
				// A sign shines out of its face; a lamp with a cone, down it; a bare bulb all around.
				float facing = dot(-l, dirCone.xyz);
				float emit = dirCone.w > 0.5 ? smoothstep(dirCone.w - 1.0, mix(dirCone.w - 1.0, 1.0, 0.4), facing) : dot(dirCone.xyz, dirCone.xyz) > 0.5 ? saturate(facing * 0.85 + 0.15) : 1.0;
				// (a street light reaches into a room only through its windows: a share of it)
				vec3 radiance = colorSize.rgb * (emit * window / (d2 + size * size)) * (extra.y > 0.5 ? 1.0 : G.dayAmbient.w * (inside ? mix(0.3, 1.0, keeps) : 1.0));
				if (max3(radiance) < 0.0015) continue;                    // (too faint here to be worth the arithmetic)
				if (extra.y > 1.5) {
					// A room's main lamp casts shadows. Far ones from its shadow map (the lamp's own view straight down, a
					// tile of the atlas, drawn when the camera comes near: neon.ts): five taps on a disc turned by this
					// pixel's noise, which the temporal anti-aliasing blends into a soft edge.
					float lit = 1.0;
					vec4 map = G.shadowOf[min(int(extra.y) - 2, 639)];
					vec3 q = p + n * 0.035 - posRadius.xyz;
					float below = -q.y;
					if (map.z > 0.0 && below > 0.5) {
						vec2 t = q.xz / (below * map.w);
						if (max(abs(t.x), abs(t.y)) < 0.985) {
							vec2 atlas = vec2(textureSize(uShadow, 0)), centre = (map.xy + (t * 0.5 + 0.5) * map.z) * atlas;
							vec2 lo = map.xy * atlas + 0.5, hi = (map.xy + map.z) * atlas - 0.5;
							float seen = 0.0;
							for (int k = 0; k < 5; k++) {
								float turn = (float(k) + noise) * 2.399963, r = sqrt((float(k) + 0.5) / 5.0) * 2.6;
								float stored = texelFetch(uShadow, ivec2(clamp(centre + vec2(cos(turn), sin(turn)) * r, lo, hi)), 0).r;
								// (the map holds near / distance below the lamp: something nearer the lamp than this point shades it)
								seen += stored * (below * 0.985 - 0.035) > SHADOW_NEAR ? 0.0 : 1.0;
							}
							lit = seen / 5.0;
						}
					}
					// Near ones (a cup on its table, a chair's leg on the floor) from the depth buffer: a short march
					// towards the lamp.
					if (lit > 0.0) {
						float blocked = 0.0, reach = min(sqrt(d2), 0.28);
						vec4 cl = G.viewProj * vec4(l, 0.0);
						for (int k = 1; k <= 4; k++) {
							vec4 c = clipLifted + cl * (reach * ((float(k) - 0.5 + noise) / 4.0));
							vec3 ndc = c.xyz / c.w;
							if (c.w <= 0.0 || any(greaterThan(abs(ndc.xy), vec2(1.0)))) break;
							float gap = viewZ(ndc.z) - viewZ(depthAt(ndc.xy * 0.5 + 0.5));
							// (behind something, and only just: a surface far in front of the ray is not in its way)
							blocked = max(blocked, smoothstep(0.012, 0.04, gap) * (1.0 - smoothstep(0.1, 0.16, gap)));
						}
						lit *= 1.0 - 0.8 * blocked;
					}
					radiance *= mix(0.04, 1.0, lit);
					unshadowed = min(unshadowed, lit);
				}
				if (extra.x > 0.0) {
					float t = G.camPos.w * 5.0 + extra.x * 40.0;
					radiance *= 0.8 + 0.2 * step(0.3, hash11(floor(t * 3.0)));
				}
				color += shade(n, v, l, radiance, albedo, f0, roughness, metallic, size / (sqrt(d2) * 3.0 + size), gloss) * mix(1.0, ao, 0.6) * grounded;
			}
		}
		if (G.params.w == 23.0) { outColor = vec4(vec3(unshadowed * grounded) * (0.15 + 0.85 * ao), 1.0); return; }
		for (int i = 0; i < 4; i++) {
			vec3 l;
			vec3 radiance = spot(i, p, l);
			if (max3(radiance) > 1e-4) color += shade(n, v, l, radiance, albedo, f0, roughness, metallic, 0.02, 1.0);
		}

		// Reflections.
		vec3 f = f0 + (max(vec3(1.0 - roughness), f0) - f0) * pow(1.0 - nv, 5.0);
		if (roughness < 0.6 && G.params.w != 22.0) {
			vec3 r = reflect(-v, n);
			float sharp = 1.0 - smoothstep(0.3, 0.6, roughness);
			bool ground = p.y < 0.08 && n.y > 0.5;
			vec3 mirrored;
			if (ground) {
				// The mirrored view shows, at this pixel, what a flat mirror would. The ripples and the stones of the road
				// bend the ray: find where the bent ray lands (the mirrored view's alpha is the length of the light's path).
				float path = textureLod(uPlanar, uv, 0.0).a;
				float beyond = clamp(path - dist, 0.5, 40.0);
				// Rough tar smears the mirror image, mostly along the line of sight: the long streaks of a wet road.
				vec3 ahead = normalize(vec3(-v.x, 0.0, -v.z)), aside = vec3(ahead.z, 0.0, -ahead.x);
				mirrored = vec3(0.0);
				// (one bent ray a frame: the frames add up to the smear)
				for (int k = 0; k < 1; k++) {
					vec2 h = hash22(gl_FragCoord.xy + mod(G.jitter.z, 64.0) * 7.31) - 0.5;
					vec3 bent = normalize(r + (ahead * h.x * 0.9 + aside * h.y * 0.25) * roughness * (8.0 / (8.0 + beyond)));
					bent.y = max(bent.y, 0.02);
					vec4 c = G.reflViewProj * vec4(p + bent * beyond, 1.0);
					vec2 ruv = c.w > 0.0 ? clamp(c.xy / c.w * 0.5 + 0.5, vec2(0.002), vec2(0.998)) : uv;
					vec4 seen = textureLod(uPlanar, ruv, 0.0);
					if (seen.a <= 0.0) seen.rgb = sky(bent) + glowAt(p + bent * 6.0, false) * 0.02;
					mirrored += min(seen.rgb, vec3(8.0));
				}
			} else {
				vec3 rr = normalize(r + (hash31(noise * 57.0 + float(G.jitter.z)) - 0.5) * roughness * 0.5);
				// (a rough surface cannot tell one cloud from another: only the smooth ones look the sky up)
				vec3 probe = (roughness < 0.32 ? sky(rr) * step(0.0, rr.y) : G.dayAmbient.rgb * 0.6 * step(0.0, rr.y)) + glowAt(p + rr * 5.0, false) * 0.03;
				// (a polished floor indoors has a ceiling over it, not the sky: what it mirrors is what is traced on screen)
				if (inside) probe *= mix(0.08, 1.0, keeps);
				// (only what is smooth enough to show a picture is traced; the rest takes the glow)
				vec4 hit = roughness < 0.32 ? traceScreen(p + n * 0.03, rr, noise) : vec4(0.0);
				mirrored = mix(probe * mix(ao, 1.0, 0.3), hit.rgb, hit.a);
			}
			color += mirrored * f * sharp;
			if (G.params.w == 5.0) { outColor = vec4(mirrored, 1.0); return; }
			if (G.params.w == 6.0) { outColor = vec4(f * sharp, 1.0); return; }
		}
	}

	// The mist, marched at half size in the pass before (fog.frag). Of the four samples around this pixel, those whose
	// transmittance is like this pixel's own distance would give are trusted: a near railing does not wear the far fog.
	float expected = exp(-G.fogMin.w * min(dist, 160.0));
	// (the four are texel centres of the half-size mist, read nearest: fetched directly, clamped to its edge as the sampler does)
	vec2 half_ = G.screen.zw * 2.0, f = fract(uv / half_ - 0.5);
	ivec2 base = ivec2(floor(uv / half_ - 0.5)), mistLast = ivec2(G.screen.xy) / 2 - 1;
	vec4 mist = vec4(0.0);
	float total = 0.0;
	for (int k = 0; k < 4; k++) {
		vec2 corner = vec2(k & 1, k >> 1);
		vec4 m = texelFetch(uMist, clamp(base + ivec2(k & 1, k >> 1), ivec2(0), mistLast), 0);
		float w = mix(1.0 - f.x, f.x, corner.x) * mix(1.0 - f.y, f.y, corner.y) / (abs(m.a - expected) + 0.03);
		mist += m * w;
		total += w;
	}
	mist /= max(total, 1e-5);
	vec3 scattered = mist.rgb;
	float through = mist.a;
	color = color * through + scattered;
	// (the cloud base is itself the top of the fog: its glow is not dimmed by the mist below it)
	if (depth <= 0.0) color += skyHere * 0.85;
	if (G.params.w == 1.0) color = textureLod(uAlbedo, uv, 0.0).rgb;
	if (G.params.w == 2.0) color = textureLod(uNormal, uv, 0.0).rgb * 0.5 + 0.5;
	if (G.params.w == 3.0) color = textureLod(uPlanar, uv, 0.0).rgb;
	if (G.params.w == 4.0) color = vec3(textureLod(uEmissive, uv, 0.0).a);
	outColor = vec4(max(color, vec3(0.0)), 1.0);
}
