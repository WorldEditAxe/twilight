#version 450
// Eight kinds of reef fish. The shape of each is its mesh (fish.ts); this is its skin. The paint is a function of where
// on the body the fragment is; under the paint every fish is made the same way: overlapping scales, a silvery layer of
// guanine crystals that mirrors the water around it, a darker back and a pale belly, thin fins held open by rays, and
// a wet, domed eye.
#include "common.glsl"
#include "scene.glsl"

layout(location = 0) in vec3 vWorld;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec4 vParams;
layout(location = 3) in vec3 vForward;
layout(location = 4) flat in vec4 vKind;
layout(location = 5) in vec3 vUp;
layout(location = 6) in vec3 vLocal;

layout(location = 0) out vec4 outColor;

const int CHROMIS = 0, YELLOW_TANG = 1, ANTHIAS = 2, SERGEANT = 3, FUSILIER = 4, BUTTERFLY = 5, BLUE_TANG = 6, SILVERSIDE = 7;

/** 1 inside a band of half-width `width` around `centre`, with an edge one pixel soft (plus `soft`). */
float band(float x, float centre, float width, float soft) {
	float d = abs(x - centre) - width;
	return 1.0 - smoothstep(-soft, soft + fwidth(x), d);
}

/** 1 where the signed distance d is negative, with an edge exactly as sharp as the screen can show. */
float inside(float d) {
	return 1.0 - smoothstep(-0.5, 0.5, d / max(fwidth(d), 1e-5));
}

void main() {
	int kind = int(vKind.x + 0.5);
	float part = floor(vParams.z + 0.5);
	vec3 n = normalize(vNormal);
	if (!gl_FrontFacing) n = -n;
	vec3 view = normalize(G.camera.xyz - vWorld);
	vec3 mirrored = reflect(-view, n);

	if (part > 2.5) {
		// The eye: a gold or silver iris around a black pupil, under a clear dome that catches the sun.
		float r = length(vParams.xy);
		vec3 iris = mix(vec3(0.62, 0.50, 0.22), vec3(0.70, 0.72, 0.70), float(kind == SILVERSIDE || kind == FUSILIER || kind == SERGEANT));
		if (kind == BLUE_TANG) iris = vec3(0.10, 0.10, 0.12);
		if (kind == BUTTERFLY) iris = vec3(0.05);                  // the eye hides in the black bar
		vec3 color = mix(vec3(0.01), iris * (0.7 + 0.5 * fract(atan(vParams.y, vParams.x) * 5.0)), smoothstep(0.46, 0.54, r));
		color *= 1.0 - 0.7 * smoothstep(0.86, 1.0, r);             // the socket's shadow
		vec3 lit = illuminate(vWorld, n, color, 0.9, 0.0, 1.0);
		lit += sunAt(vWorld.y) * pow(max(dot(mirrored, normalize(G.sun.xyz + vec3(0.0, 0.6, 0.0))), 0.0), 90.0) * 2.5;
		lit += inscatter(vWorld, mirrored, 30.0) * 0.5 * pow(1.0 - max(dot(n, view), 0.0), 3.0);
		outColor = vec4(throughWater(lit, vWorld), 1.0);
		return;
	}

	float fin = min(part, 1.0);
	float x = vParams.x, y = vParams.y;
	// A little noise in every edge and a shift per fish: no pattern on a living animal is ruled with a pen, and no two
	// wear it alike.
	vec4 blotch = texture(uDetail, vec2(x * 1.3 + vKind.y, y * 0.9));
	x = (x + (blotch.r - 0.5) * 0.025 - 0.5) * (0.96 + 0.08 * vKind.z) + 0.5 + (vKind.w - 0.5) * 0.02;
	y += (blotch.a - 0.5) * 0.03 + (vKind.z - 0.5) * 0.03;
	float tailFin = fin * smoothstep(0.74, 0.8, vParams.x);
	float high = vLocal.y;                                        // height in body lengths, for marks that must keep their shape

	// silver: how much of the flank is mirror; the rest is pigment.
	vec3 color;
	float silver = 0.35;
	if (kind == CHROMIS) {
		color = mix(vec3(0.46, 0.64, 0.50), vec3(0.20, 0.46, 0.42), smoothstep(0.3, 0.8, y));
		silver = 0.5;
	} else if (kind == YELLOW_TANG) {
		color = mix(vec3(0.84, 0.68, 0.10), vec3(0.72, 0.54, 0.06), smoothstep(0.4, 0.9, y));
		color = mix(color, vec3(0.95, 0.93, 0.86), band(x, 0.79, 0.014, 0.004) * band(y, 0.5, 0.2, 0.05));   // the white tail spine
		silver = 0.06;
	} else if (kind == ANTHIAS) {
		color = mix(vec3(0.84, 0.40, 0.16), vec3(0.80, 0.30, 0.42), smoothstep(0.3, 0.9, x));
		color = mix(color, vec3(0.52, 0.30, 0.72), 0.6 * band(y, 0.5, 0.04, 0.03) * smoothstep(0.3, 0.1, x));
		silver = 0.15;
	} else if (kind == SERGEANT) {
		// Silver-white, a yellow wash over the back, five black bars that narrow toward the belly.
		color = mix(vec3(0.72, 0.76, 0.76), vec3(0.76, 0.68, 0.22), smoothstep(0.55, 0.9, y) * smoothstep(0.75, 0.2, x));
		float bars = 0.0;
		for (int i = 0; i < 5; i++) bars = max(bars, band(x, 0.235 + 0.105 * float(i), 0.024 * (0.45 + 0.75 * y), 0.006));
		color = mix(color, vec3(0.04, 0.05, 0.07), bars * smoothstep(0.08, 0.3, y) * 0.95 * (1.0 - tailFin));
		silver = 0.32;
	} else if (kind == FUSILIER) {
		// Blue above, a yellow stripe from the eye to the tail, silver-white below; yellow tail lobes tipped dark.
		color = mix(vec3(0.76, 0.78, 0.80), vec3(0.16, 0.40, 0.74), smoothstep(0.52, 0.62, y));
		color = mix(color, vec3(0.90, 0.76, 0.14), band(y, 0.70, 0.07, 0.02) * 0.92);
		color = mix(color, vec3(0.16, 0.40, 0.74), smoothstep(0.80, 0.86, y));
		color = mix(color, vec3(0.90, 0.76, 0.14), tailFin * 0.9);
		color = mix(color, vec3(0.08, 0.08, 0.10), tailFin * smoothstep(0.93, 0.98, vParams.x));
		silver = 0.55 * smoothstep(0.62, 0.5, y) + 0.12;
	} else if (kind == BUTTERFLY) {
		// White in front, yellow behind; fine grey lines that follow the scale rows, slanting up and back on the upper
		// flank and down and back below; a black bar through the eye; a false eye-spot high on the rear of the dorsal fin.
		color = mix(vec3(0.90, 0.88, 0.82), vec3(0.92, 0.72, 0.12), smoothstep(0.52, 0.74, x + 0.25 * (y - 0.5)));
		float rows = y > 0.52 ? x * 0.75 + y * 0.6 : x * 0.75 - y * 0.6 + 0.62;
		float lines = smoothstep(0.55, 0.95, sin(rows * 150.0 + (blotch.g - 0.5) * 2.0));
		color *= 1.0 - 0.3 * lines * smoothstep(0.26, 0.34, x) * smoothstep(0.80, 0.68, x) * (1.0 - fin);
		color = mix(color, vec3(0.035), band(vParams.x, 0.168, 0.026, 0.004) * smoothstep(0.05, 0.2, vParams.y));
		color = mix(color, vec3(0.035), inside(distance(vec2(vParams.x, high), vec2(0.70, 0.27)) - 0.034));
		color = mix(color, vec3(0.035), band(vParams.x, 0.845, 0.008, 0.003) * (1.0 - fin));
		silver = 0.08;
	} else if (kind == BLUE_TANG) {
		// Royal blue. The black "palette": a line from the eye along the back to the tail, hooking forward along the
		// mid-flank to end behind the pectoral fin, around an oval of blue. Drawn as distances, so its edge is crisp.
		color = mix(vec3(0.10, 0.30, 0.86), vec3(0.06, 0.20, 0.72), smoothstep(0.3, 0.9, y));
		vec2 p = vec2(vParams.x, high);
		vec2 q = (p - vec2(0.50, 0.045)) / vec2(0.215, 0.095);
		float loop_ = abs(length(q) - 1.0) * 0.095 - 0.021;                // the hook's ring
		loop_ = max(loop_, -(q.x + 0.55 - 0.9 * q.y));                     // open at the lower front
		float backLine = max(0.165 - 0.07 * smoothstep(0.2, 0.75, p.x) - high, 0.19 - p.x);   // everything above this line, from behind the eye
		backLine = max(backLine, p.x - 0.80);
		float mark = min(loop_, backLine);
		color = mix(color, vec3(0.012, 0.014, 0.03), inside(mark) * (1.0 - tailFin));
		// The tail: yellow wedge, black upper and lower edges; and the yellow spine on the stalk.
		float wedge = abs(high) - 0.02 - (vParams.x - 0.78) * 0.42;
		color = mix(color, vec3(0.012, 0.014, 0.03), tailFin);
		color = mix(color, vec3(0.92, 0.78, 0.10), inside(wedge) * smoothstep(0.76, 0.80, vParams.x));
		color = mix(color, vec3(0.10, 0.30, 0.86), fin * (1.0 - tailFin) * step(part, 1.5) * 0.85);
		color = mix(color, vec3(0.012, 0.014, 0.03), fin * (1.0 - tailFin) * step(part, 1.5) * smoothstep(0.8, 0.95, fract(vParams.z) * 10000.0));
		silver = 0.1;
	} else {
		color = mix(vec3(0.72, 0.76, 0.78), vec3(0.20, 0.32, 0.36), smoothstep(0.62, 0.85, y));
		color = mix(color, vec3(0.90, 0.94, 0.96), band(y, 0.56, 0.05, 0.02));
		silver = 1.0;
	}
	silver *= 1.0 - fin;

	// Hue, saturation and brightness wander from fish to fish.
	color *= 1.0 + (vKind.yzw - 0.5) * vec3(0.12, 0.10, 0.12);
	color = mix(vec3(dot(color, vec3(0.3, 0.5, 0.2))), color, 0.82 + 0.3 * vKind.w) * (0.88 + 0.24 * vKind.y);
	silver *= 0.8 + 0.4 * vKind.z;
	// The shadow under the gill cover's edge (fish.ts), and the mouth: a short dark slit at the tip of the snout.
	float shade = mix(vParams.w, 1.0, fin);
	float mouth = band(y, 0.42, 0.05, 0.03) * smoothstep(0.022, 0.008, vParams.x) * (1.0 - fin);
	color *= shade * (1.0 - 0.7 * mouth);
	// Countershading: darker above, paler below, which hides a fish from above and from below.
	color *= mix(1.12, 0.72, smoothstep(0.3, 0.95, y) * (1.0 - fin)) * (0.9 + 0.2 * blotch.g);

	// Scales: rows of overlapping plates, offset like roof tiles. Each tilts a little and is dark where the next one
	// covers it. Measured in body lengths, so that they are the same size on a deep fish and a slender one; the head
	// has none.
	float body = (1.0 - fin) * smoothstep(0.17, 0.25, vParams.x);
	vec2 cell = vec2(vLocal.x * 62.0, vLocal.y * 54.0);
	cell.x += 0.5 * mod(floor(cell.y), 2.0);
	// Too small to see, scales must not shimmer: they fade out with distance.
	body *= smoothstep(0.9, 0.3, fwidth(cell.x));
	vec2 inCell = fract(cell) - 0.5;
	float scaleEdge = smoothstep(0.3, 0.52, length(inCell * vec2(1.0, 1.2) - vec2(0.2, 0.0)));
	n = normalize(n + body * (vForward * inCell.x * 0.45 - vUp * inCell.y * 0.22));
	color *= 1.0 - 0.14 * scaleEdge * body;

	// Fins: translucent membranes on bony rays; thinner, and so paler, toward the free edge.
	float rays = 0.5 + 0.5 * sin(vParams.w * (part > 1.5 ? 44.0 : 90.0));
	float edge = fin * fract(vParams.z) * 10000.0;
	color = mix(color, color * (0.6 + 0.5 * rays), fin);
	float scatter = mix(0.25, 1.6, fin);

	float facing = max(dot(n, view), 0.0);
	mirrored = reflect(-view, n);
	// Pigment, lit like everything else on the reef: the sun and its caustics, the blue of the water column from above
	// and around, the sand's warm bounce from below.
	vec3 lit = illuminate(vWorld, n, color * (1.0 - 0.6 * silver), mix(1.0, 0.85, fin), scatter, mix(0.3, 0.85, silver));
	// The mirror: the flank shows the water in the direction it reflects; bright looking up at it, dark looking down,
	// which is why a silver fish seen side-on nearly disappears, and flashes when it rolls.
	vec3 surroundings = inscatter(vWorld, mirrored, 40.0) * 1.15 + sunAt(vWorld.y) * 0.05 * smoothstep(-0.2, 0.9, mirrored.y);
	vec3 glint = sunAt(vWorld.y) * sunShadow(vWorld, n) * pow(max(dot(mirrored, G.sun.xyz), 0.0), 18.0) * 0.9;
	// Guanine crystals are stacked thin films: their tint slides from blue-green to pink with the angle.
	vec3 film = 0.5 + 0.5 * cos(6.2832 * (facing * 1.2 + vec3(0.0, 0.33, 0.67)) + vKind.y * 3.0);
	lit += (surroundings + glint) * silver * mix(vec3(1.0), film, 0.2) * (0.75 - 0.25 * scaleEdge);
	// Light gets into a thin fin and out again all along its edge: a soft bright rim in the fin's own colour.
	lit += sunAt(vWorld.y) * color * fin * (0.10 + 0.25 * edge * edge) * (0.4 + 0.6 * pow(1.0 - facing, 2.0)) / PI;
	outColor = vec4(throughWater(lit, vWorld), 1.0);
}
