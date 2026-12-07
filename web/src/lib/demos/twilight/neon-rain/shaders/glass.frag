#version 450
// Glass: shop windows, doors, fridge doors, the sides of a crane game. Drawn after everything solid, over it. What a
// pane does to the picture:
//   reflects   more the more it is seen edge-on (Fresnel): the street traced through the depth buffer into last
//              frame's picture where it is on screen; where it is not, the signs and lamps of the street themselves
//              (the light list of the cell the reflected ray runs into, each light a glowing disc) over the colour of
//              the light volume along the ray;
//   tints      what is behind it, faintly green, and scatters some of it in its smudges and its film of dirt;
//   carries    rain (outside): beads that act as little lenses (the street behind them upside down, a dark rim, a
//              glint), trails running down with a fatter drop at their head, clearing the beads in their path;
//              condensation (a fridge's door): a soft fog creeping in from the edges, a few drops, the middle clear.
#include "common.glsl"

layout(set = 1, binding = 0) uniform sampler2D uDepth;
layout(set = 1, binding = 1) uniform sampler3D uFog;
layout(set = 1, binding = 2) uniform sampler2D uNoise;
layout(set = 1, binding = 4) uniform sampler2D uHistory;
layout(set = 1, binding = 5, std430) readonly buffer Cells { uint cells[]; };
layout(set = 1, binding = 6, std430) readonly buffer Lights { vec4 lights[]; };

/** The depth buffer at uv as its nearest-texel sampler reads it (the texel uv falls in, clamped to the edge), fetched
 *  directly: the same value, without the work a sampled read costs here. */
float depthAt(vec2 uv) { return texelFetch(uDepth, ivec2(clamp(uv * G.screen.xy, vec2(0.0), G.screen.xy - 1.0)), 0).r; }

layout(location = 0) in vec3 vWorld;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUv;
layout(location = 7) flat in vec4 vB;
layout(location = 0) out vec4 outColor;

/** Last frame's picture where the world point p was; a: 0 off screen. */
vec4 lastFrame(vec3 p) {
	vec4 c = G.prevViewProj * vec4(p, 1.0);
	vec2 uv = c.xy / c.w * 0.5 + 0.5;
	vec2 edge = smoothstep(vec2(0.0), vec2(0.06), uv) * smoothstep(vec2(0.0), vec2(0.06), 1.0 - uv);
	return vec4(textureLod(uHistory, clamp(uv, vec2(0.001), vec2(0.999)), 0.0).rgb, c.w > 0.0 ? edge.x * edge.y * G.jitter.w : 0.0);
}

/** The street in the glass: the reflected ray marched through the depth buffer into last frame's picture. */
vec4 traceStreet(vec3 p, vec3 r, float noise) {
	float stepLength = 0.3, travelled = stepLength * (0.4 + noise);
	// (a point's clip position is linear along the ray: where it starts and how it moves per metre, then no matrix per step)
	vec4 cp = G.viewProj * vec4(p, 1.0), cr = G.viewProj * vec4(r, 0.0);
	float last = 0.0;
	for (int i = 0; i < 10; i++) {
		vec4 c = cp + cr * travelled;
		if (c.w <= 0.0) break;
		vec3 ndc = c.xyz / c.w;
		vec2 uv = ndc.xy * 0.5 + 0.5;
		if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) break;
		float behind = viewZ(ndc.z) - viewZ(depthAt(uv));
		if (behind > 0.0 && behind < 0.8 + travelled * 0.15) {
			// Close in on the surface between the last two steps.
			float a = last, b = travelled;
			for (int k = 0; k < 3; k++) {
				float m = (a + b) * 0.5;
				vec4 cm = cp + cr * m;
				vec3 nm = cm.xyz / cm.w;
				if (viewZ(nm.z) > viewZ(depthAt(nm.xy * 0.5 + 0.5))) b = m; else a = m;
			}
			vec4 seen = lastFrame(p + r * b);
			return vec4(seen.rgb, seen.a * smoothstep(16.0, 9.0, travelled));
		}
		last = travelled;
		travelled += stepLength;
		stepLength *= 1.38;
	}
	return vec4(0.0);
}

/** What the reflected ray from p sees off screen: the lights of the street as discs, over the glow of the volume. */
vec3 streetLights(vec3 p, vec3 r, vec3 n, bool outside) {
	vec3 sum = vec3(0.0);
	// (the glow along the ray: the colour of the light the ray passes through, a few metres of it)
	for (int k = 0; k < 4; k++) {
		vec3 q = (p + r * (1.2 + float(k) * float(k) * 1.1) - G.fogMin.xyz) * G.fogInvSize.xyz;
		sum += textureLod(uFog, clamp(q, vec3(0.005), vec3(0.995)), 0.0).rgb;
	}
	sum *= 0.005 * G.dayAmbient.w;
	// The lights of the cells the ray runs through, near, middle and far (each light counted in the stretch of the ray
	// it is level with: a light is in the lists of several cells).
	// (only from the street side: a pane indoors sees the shop, whose own lamps are hidden in fittings that are traced)
	for (int probe = 0; probe < (outside ? 3 : 0); probe++) {
		float from = probe == 0 ? 0.0 : probe == 1 ? 3.5 : 7.0, to = probe == 0 ? 3.5 : probe == 1 ? 7.0 : 40.0;
		vec3 g = (p + r * (probe == 0 ? 2.0 : probe == 1 ? 5.0 : 9.0) - G.gridMin.xyz) / G.gridMin.w;
		if (any(lessThan(g, vec3(0.0))) || any(greaterThanEqual(g, G.gridDim.xyz))) break;
		ivec3 ci = ivec3(g);
		int cell = (ci.z * int(G.gridDim.y) + ci.y) * int(G.gridDim.x) + ci.x;
		uint first = cells[cell * 2], count = cells[cell * 2 + 1];
		for (uint k = 0u; k < count; k++) {
			uint li = (first + k) * 5u;
			vec4 posRadius = lights[li], colorSize = lights[li + 1u], dirCone = lights[li + 2u], extra = lights[li + 3u];
			bool facing = dot(dirCone.xyz, dirCone.xyz) > 0.5;
			// (a sign's light stands a little out from its face: the disc is the face)
			vec3 centre = posRadius.xyz - (facing && dirCone.w < 0.5 ? dirCone.xyz * 0.25 : vec3(0.0));
			vec3 d = centre - p;
			float along = dot(d, r);
			if (along < from || along >= to || dot(d, n) <= 0.0 || extra.y > 0.5) continue;   // (a shop's own lamps are hidden in its fittings: those are traced, on screen)
			float dist2 = dot(d, d), dist = sqrt(dist2);
			vec3 l = d / dist;
			float size = max(colorSize.a, 0.12) * (facing ? 1.5 : 1.0);
			float spread = sq(size / dist) + 0.0006;             // angular size squared, and a little blur
			float off = 2.0 * (1.0 - dot(r, l));                 // angle to the ray, squared
			float disc = exp(-off / spread * 1.6);
			if (disc < 0.002) continue;
			float emit = dirCone.w > 0.5 ? smoothstep(dirCone.w - 1.0, mix(dirCone.w - 1.0, 1.0, 0.4), dot(-l, dirCone.xyz)) : facing ? saturate(dot(-l, dirCone.xyz) * 0.85 + 0.15) : 1.0;
			// The brightness of the light's face: its power over its area.
			sum += colorSize.rgb * emit * disc * 4.0 / (PI * size * size * 0.8 + 0.04) * (extra.y > 0.5 ? 1.0 : G.dayAmbient.w);
		}
	}
	return sum;
}

/** A field of beads on the pane (p in metres): xy: where in the bead (unit disc), z: coverage. */
vec3 beads(vec2 p, float cell, float seed, float density) {
	vec2 q = p / cell, id = floor(q), f = fract(q);
	vec3 h = hash31(hash21(id + seed) * 91.7 + seed);
	if (h.z > density) return vec3(0.0);
	float r = 0.1 + 0.22 * h.x * h.x;
	vec2 c = 0.34 + 0.32 * hash22(id * 1.37 + seed * 3.1);
	vec2 d = (f - c) / r;
	d.y *= d.y > 0.0 ? 1.0 : 0.82;                        // (weighed down: fuller at the bottom)
	float pixel = max(fwidth(q.x), fwidth(q.y)) / r;
	float cover = saturate((1.0 - length(d)) / max(pixel, 0.02));
	return vec3(d, cover * smoothstep(1.6, 0.6, pixel) + smoothstep(0.6, 1.6, pixel) * 0.6 * step(length(d), 1.0));
}

void main() {
	vec3 n = normalize(vNormal), v = normalize(G.camPos.xyz - vWorld);
	if (dot(n, v) < 0.0) n = -n;
	vec3 up = vec3(0.0, 1.0, 0.0), t = normalize(cross(up, n));
	float time = G.camPos.w, noise = ign(gl_FragCoord.xy);
	float dist = length(G.camPos.xyz - vWorld);
	// (a pane with the street on one side of it is rained on; a fridge's door is not)
	bool outside = !(indoors(vWorld + n * 0.3) && indoors(vWorld - n * 0.3));
	bool rainSide = outside && !indoors(vWorld + n * 0.3);
	float cold = step(0.5, vB.w);
	float rainy = rainSide ? G.params.x : 0.0;
	// Coordinates on the pane in metres (the same on both faces, so that what is seen through matches).
	vec3 face = normalize(vNormal);
	vec2 p = vec2(dot(vWorld.xz, vec2(face.z, -face.x)), vWorld.y);
	vec2 e = min(vUv, 1.0 - vUv);

	// -- what is on the glass ---------------------------------------------------------------------------------------------
	vec2 lens = vec2(0.0);       // where in a drop (unit disc)
	float drop = 0.0;            // how much of the pixel a drop covers
	if (rainy > 0.0 && dist < 22.0) {
		// Trails: now and then a drop gets heavy enough to run, wandering down its column and thinning behind it.
		float colW = 0.05, cx = floor(p.x / colW);
		vec3 h = hash31(cx * 7.31 + vB.x * 13.0);
		float trailed = 0.0;
		if (h.x < 0.42) {
			float speed = 0.05 + 0.22 * h.y * h.y;
			float head = 3.4 - mod(time * speed + h.z * 40.0, 3.9);
			float x0 = (cx + 0.5 + 0.22 * (h.y - 0.5)) * colW + 0.006 * sin(p.y * 9.0 + h.x * 30.0) + 0.003 * sin(p.y * 27.0 + h.z * 11.0);
			float above = p.y - head, len = 0.3 + 1.1 * h.z;
			float dx = p.x - x0;
			// (where it has been the glass is wiped clean of beads)
			trailed = step(abs(dx), 0.012) * step(-0.01, above) * step(above, len * 2.5);
			float width = above < 0.0 ? 0.0085 * sqrt(max(0.0, 1.0 - sq(above / 0.011))) : mix(0.0055, 0.0018, saturate(above / len)) * (0.75 + 0.25 * sin(above * 70.0 + h.y * 9.0)) * step(above, len);
			float pixel = fwidth(p.x);
			if (width > 0.0) {
				float c = saturate((width - abs(dx)) / max(pixel, 1e-4)) * min(1.0, width / max(pixel, 1e-4) * 1.5);
				if (c > drop) { drop = c; lens = vec2(dx / width, above < 0.0 ? above / 0.011 : 0.0); }
			}
		}
		// Beads: two sizes, fewer where a trail has run.
		vec3 b1 = beads(p, 0.032, vB.x * 7.0, 0.55 * (1.0 - trailed));
		vec3 b2 = beads(p + 0.013, 0.06, vB.x * 3.0 + 5.0, 0.22 * (1.0 - trailed));
		if (b2.z > drop) { drop = b2.z; lens = b2.xy; }
		if (b1.z > drop) { drop = b1.z; lens = b1.xy; }
		drop *= rainy * smoothstep(22.0, 12.0, dist);
	}
	float frost = 0.0;
	if (cold > 0.5) {
		// Condensation on a fridge's door: thick at the frame, thinning towards a clear middle, in soft tongues.
		float tongues = texture(uNoise, vUv * vec2(1.1, 0.7) + vB.x).r * 0.6 + texture(uNoise, vUv * vec2(3.0, 2.2) + vB.x * 2.0).r * 0.4;
		float edge = min(e.x * 1.25, e.y * 2.6) - (tongues - 0.5) * 0.12;
		frost = smoothstep(0.14, 0.0, edge) * 0.75;
		vec3 d = beads(p, 0.024, vB.x * 5.0, 0.45);
		float fringe = smoothstep(0.02, 0.08, edge) * smoothstep(0.2, 0.1, edge);   // drops gather where the fog thins
		drop = d.z * fringe;
		lens = d.xy;
	}
	// Smudges (hands at hand height, a mop's arcs low down) and a film of dirt, thicker at the bottom of a street pane.
	float smear = texture(uNoise, p * vec2(0.9, 0.6) + vB.x).r;
	float smudge = smoothstep(0.55, 0.85, smear) * (0.35 + 0.65 * smoothstep(0.7, 1.1, p.y) * smoothstep(1.7, 1.3, p.y));
	smudge += smoothstep(0.62, 0.9, texture(uNoise, p * 2.7 + 3.1).g) * 0.35;
	float grime = outside ? smoothstep(0.35, 0.0, vUv.y) * (0.5 + 0.5 * texture(uNoise, p * vec2(3.0, 0.4)).r) : 0.0;
	float film = (0.12 * smudge + 0.25 * grime) * (1.0 - cold * 0.5);

	// -- reflection ---------------------------------------------------------------------------------------------------------
	vec4 wobble = texture(uNoise, p * vec2(1.7, 0.6) + vB.x);
	vec3 nr = normalize(n + (t * (wobble.r - 0.5) + up * (wobble.g - 0.5)) * 0.012);     // (float glass is not quite flat)
	float cosine = max(dot(nr, v), 0.0);
	// Glass (n = 1.5) reflects from both its faces: R per face (Schlick), 2R / (1 + R) for the pair; a little more for
	// its film of dirt. About a tenth head on, a quarter at seventy degrees, more than half at eighty.
	float single = 0.045 + 0.955 * pow(1.0 - cosine, 5.0);
	float fresnel = min(2.0 * single / (1.0 + single) + 0.02, 1.0);
	vec3 r = reflect(-v, nr);
	// (smudged glass blurs what it mirrors: the frames add the jittered rays up)
	r = normalize(r + (hash31(noise * 37.0 + mod(G.jitter.z, 64.0)) - 0.5) * (0.006 + 0.04 * smudge + 0.06 * grime));
	vec3 mirrored = streetLights(vWorld, r, n, outside) + G.dayAmbient.rgb * (0.35 + 0.4 * max(r.y, 0.0)) + G.fogAmbient.rgb * 0.05;
	vec4 street = traceStreet(vWorld + n * 0.04, r, noise);
	mirrored = mix(mirrored, street.rgb, street.a);
	mirrored = min(mirrored, vec3(30.0));

	// -- what is behind, as the pane passes it on ---------------------------------------------------------------------------
	vec4 behind = lastFrame(vWorld - n * 0.05);
	vec3 back = behind.a > 0.0 ? behind.rgb : vec3(0.0);
	// Plate glass is green at its edges and faintly green through: take a little red and blue away.
	vec3 transmit = vec3(0.86, 0.93, 0.9);
	float alpha = 1.0 - transmit.g;                                  // (blended: dst * (1 - alpha) + src)
	vec3 src = back * (transmit - transmit.g) * behind.a;            // (the rest of the tint, from last frame)
	// Its dirt scatters the light passing through it, and the light falling on it.
	vec3 lightOn = G.dayAmbient.rgb * 0.6 + textureLod(uFog, clamp((vWorld + n * 0.5 - G.fogMin.xyz) * G.fogInvSize.xyz, vec3(0.005), vec3(0.995)), 0.0).rgb * G.dayAmbient.w * 0.3 + (outside ? vec3(0.0) : vec3(0.3));
	src += (back * 0.45 + lightOn) * film;
	alpha += film * 0.5;
	src += mirrored * fresnel;
	alpha += fresnel * 0.7;
	// The cut edge of the pane: a bright green line where it meets its frame.
	float pxE = max(fwidth(vUv.x), fwidth(vUv.y));
	float rim = 1.0 - smoothstep(0.0, 2.0 * pxE + 0.002, min(e.x, e.y));
	src += vec3(0.25, 0.45, 0.38) * (0.15 + luma(back) * 0.6 + luma(mirrored) * 0.3) * rim;
	alpha += rim * 0.3;
	// Condensation: a cold white fog lit by the fridge's tubes, hiding what is behind more the thicker it is.
	src += (vec3(0.62, 0.7, 0.78) + back * 0.35) * frost * 0.55;
	alpha += frost * 0.55;

	// -- drops: little lenses, the world behind upside down in them, a dark rim, a glint ------------------------------------
	if (drop > 0.002) {
		float l2 = min(dot(lens, lens), 1.0);
		vec3 bend = t * lens.x + up * lens.y;
		vec3 nd = normalize(n * sqrt(1.0 - l2) + bend * 0.9);
		vec4 seen = lastFrame(vWorld - n * 0.6 - bend * (cold > 0.5 ? 0.08 : 0.3));
		vec3 through = (seen.a > 0.0 ? seen.rgb : back) * transmit * (1.0 - (cold > 0.5 ? 0.4 : 0.75) * smoothstep(0.35, 1.0, l2));
		float fd = 0.04 + 0.96 * pow(1.0 - max(dot(nd, v), 0.0), 5.0);
		vec3 shine = mirrored * 0.7 + G.dayAmbient.rgb * 0.5;          // (the drop's curved face mirrors much the same)
		vec3 glint = (mirrored * 0.5 + G.dayAmbient.rgb + vec3(0.12)) * smoothstep(0.75, 0.95, dot(normalize(lens + 1e-4), normalize(vec2(-0.45, 0.6)))) * smoothstep(0.2, 0.55, l2) * smoothstep(0.95, 0.7, l2);
		vec3 dropColor = through * (1.0 - fd) + shine * fd + glint;
		if (cold > 0.5) dropColor = mix(dropColor, vec3(0.6, 0.68, 0.75), 0.15);
		src = mix(src, dropColor, drop);
		alpha = mix(alpha, 1.0, drop);
	}
	outColor = vec4(src, clamp(alpha, 0.0, 1.0));
	if (G.params.w == 24.0) outColor = vec4(mirrored, 1.0);           // (development: ?neon-debug=24, what the glass mirrors)
}
