// What the street is made of. Every surface carries a material id; material() turns the interpolated vertex into a
// Surface (base colour, normal, roughness, metalness, emission) with procedural detail in world space, so nothing tiles:
// asphalt with puddles and rain rings, stained concrete, small glazed tiles, shutters, timber, cloth, tatami, carpet,
// signs from the atlas, LED screens. Rain makes everything darker and glossier. (Nothing here is a picture of a room:
// behind every window there is one.)

layout(set = 1, binding = 0) uniform sampler2D uNoise;   // r: soft noise, g: fine noise, b: cells, a: white
layout(set = 1, binding = 1) uniform sampler2D uAtlas;   // every sign (sRGB)

layout(location = 0) in vec3 vWorld;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUv;
layout(location = 3) in vec4 vColor;
layout(location = 4) in vec3 vMaterial;
layout(location = 5) flat in int vId;
layout(location = 6) flat in vec4 vA;
layout(location = 7) flat in vec4 vB;
layout(location = 8) in vec3 vLocal;

const int M_PLAIN = 0, M_ASPHALT = 1, M_CONCRETE = 2, M_TILE = 3, M_RIBBED = 4, M_SIGN = 5, M_WINDOW = 6, M_EMISSIVE = 7,
	M_GLASS = 8, M_FABRIC = 9, M_SCREEN = 10, M_BAG = 11, M_WOOD = 12, M_POSTER = 13, M_PAINT = 14, M_MANHOLE = 15,
	M_GRILLE = 16, M_SHOP = 17, M_TRAINWIN = 18, M_FACADE = 19, M_CARPET = 20, M_PAINTED = 21, M_VINYL = 22, M_CERAMIC = 23,
	M_TATAMI = 24, M_RUG = 25;

struct Surface {
	vec3 albedo;
	vec3 normal;
	float roughness;
	float metallic;
	vec3 emissive;
	float ao;
};

vec3 toLinear(vec3 c) { return pow(c, vec3(2.2)); }

/** Noise looked up on the three world planes and blended by the normal: no UVs needed, no seams, no stretching. */
vec4 triplanar(vec3 p, vec3 n, float scale) {
	vec3 w = abs(n);
	w = w * w;
	w /= w.x + w.y + w.z;
	return texture(uNoise, p.zy * scale) * w.x + texture(uNoise, p.xz * scale) * w.y + texture(uNoise, p.xy * scale) * w.z;
}

/** Coordinates on a surface in metres: u along it (horizontal for walls), v up; for floors, the ground plane. */
vec2 surfaceUv(vec3 p, vec3 n) {
	vec3 a = abs(n);
	if (a.y > 0.7) return p.xz;
	return a.x > a.z ? vec2(p.z, p.y) : vec2(p.x, p.y);
}

/** Tangent and bitangent for a normal (walls: horizontal and up). */
void basis(vec3 n, out vec3 t, out vec3 b) {
	vec3 up = abs(n.y) > 0.95 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
	t = normalize(cross(up, n));
	b = cross(n, t);
}

/** Rings spreading from raindrops that hit standing water: the slope of the water at p (two layers of cells). */
vec2 rainRings(vec2 p, float time) {
	vec2 slope = vec2(0.0);
	for (int layer = 0; layer < 1; layer++) {
		vec2 q = p * 3.6;
		vec2 cell = floor(q);
		for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
			vec2 c = cell + vec2(i, j);
			vec2 h = hash22(c + float(layer) * 31.0);
			float age = fract(time * (0.9 + h.x * 0.5) + h.y * 7.0);        // each cell's drop, again and again
			vec2 d = q - (c + 0.2 + 0.6 * hash22(c * 1.7 + 3.0));
			float r = length(d), front = age * 1.25;
			float wave = sin((r - front) * 34.0) * smoothstep(0.14, 0.0, abs(r - front)) * (1.0 - age) * (1.0 - age);
			slope += (d / max(r, 1e-3)) * wave;
		}
	}
	return slope;
}

/** `flicker`: a tired neon tube. Most signs are steady; a few stutter, one in a while goes dark for a moment. */
float flicker(float seed, float time) {
	float kind = hash11(seed * 13.7);
	if (kind > 0.16) return 1.0;
	float t = time * (kind < 0.06 ? 13.0 : 5.0) + seed * 40.0;
	float n = hash11(floor(t)) * hash11(floor(t * 0.37) + 4.0);
	return kind < 0.06 ? mix(0.25, 1.0, step(0.12, n)) : 0.82 + 0.18 * step(0.3, hash11(floor(t * 3.0)));
}

Surface material() {
	Surface s;
	// (indoors nothing is wet, but for what feet and umbrellas carry in: the floor is damp a few steps from the door)
	int roomIndex = interiorAt(vWorld);
	bool isIndoors = roomIndex >= 0;
	float time = G.camPos.w, wet = G.params.x;
	if (isIndoors) {
		float trodden = texture(uNoise, vWorld.xz * 0.37).r * 0.6 + texture(uNoise, vWorld.xz * 1.9).g * 0.4;
		wet *= step(vWorld.y, 0.6) * step(0.7, vNormal.y) * smoothstep(2.6, 0.5, fromFront(roomIndex, vWorld)) * smoothstep(0.3, 0.62, trodden) * 0.85;
	}
	vec3 n = normalize(vNormal);
	if (!gl_FrontFacing) n = -n;
	vec3 base = toLinear(vColor.rgb) * mix(vec3(1.0), vA.rgb, vColor.a);
	s.albedo = base;
	s.normal = n;
	s.roughness = vMaterial.x;
	s.metallic = vMaterial.y;
	s.emissive = vec3(0.0);
	s.ao = vMaterial.z;
	vec3 view = normalize(vWorld - G.camPos.xyz);
	float dist = length(vWorld - G.camPos.xyz);
	vec3 t, b;
	basis(n, t, b);
	// How much rain reaches this surface: all of it from above, runs and streaks down the walls.
	float up = saturate(n.y);
	vec2 suv = surfaceUv(vWorld, n);
	float streak = texture(uNoise, vec2(suv.x * 0.9, suv.y * 0.035)).r;
	float soak = wet * mix(smoothstep(0.42, 0.7, streak) * 0.7, 1.0, smoothstep(0.1, 0.6, up));

	if (vId == M_ASPHALT) {
		vec2 p = vWorld.xz;
		float low = texture(uNoise, p * 0.021).r * 0.65 + texture(uNoise, p * 0.057 + 0.37).r * 0.35;
		// Water collects along the gutters and in the worn middle of the lane.
		float lane = vColor.a > 0.5 ? 0.0 : 0.10 * smoothstep(1.2, 2.6, abs(p.x)) * step(abs(p.x), 3.2);
		float pool = smoothstep(0.53, 0.60, low + lane) * wet;
		vec4 fine = texture(uNoise, p * 1.9), grit = texture(uNoise, p * 7.3);
		float tarPatch = step(0.62, texture(uNoise, floor(p * vec2(0.4, 0.13)) * 0.173).a);      // repairs: darker, newer tar
		s.albedo = mix(vec3(0.050, 0.050, 0.054), vec3(0.028), tarPatch) * (0.7 + 0.6 * grit.a) * (0.8 + 0.4 * fine.r);
		// The stones in the tar.
		vec2 e = vec2(0.012, 0.0);
		float h0 = texture(uNoise, p * 5.1).g, hx = texture(uNoise, (p + e.xy) * 5.1).g, hz = texture(uNoise, (p + e.yx) * 5.1).g;
		vec2 slope = vec2(hx - h0, hz - h0) * 1.2 * (1.0 - pool) * smoothstep(30.0, 4.0, dist);
		// Paint: the edge lines of the lane, worn through.
		float wear = smoothstep(0.35, 0.6, fine.g + grit.a * 0.3);
		float lineX = vColor.a > 0.5 ? 0.0 : smoothstep(0.075, 0.06, abs(abs(p.x) - 2.35)) * wear;
		s.albedo = mix(s.albedo, vec3(0.55, 0.55, 0.5), lineX);
		// Standing water: flat but for the rings of the rain and a shiver of wind.
		vec2 rings = pool > 0.01 && dist < 18.0 ? rainRings(p, time) * 1.6 * G.params.y * smoothstep(18.0, 9.0, dist) : vec2(0.0);
		vec2 wind = (texture(uNoise, p * 0.9 + time * vec2(0.05, 0.03)).rg - 0.5) * 0.03;
		slope += pool * (rings * 0.16 + wind);
		s.normal = normalize(vec3(-slope.x, 1.0, -slope.y));
		s.albedo *= mix(1.0, 0.55, wet) * mix(1.0, 0.6, pool);
		s.roughness = mix(mix(0.85, 0.2 + 0.2 * mix(0.5, grit.g, smoothstep(30.0, 8.0, dist)), wet), 0.02, pool);
		s.ao *= 1.0;
		return s;
	}

	if (vId == M_CONCRETE || vId == M_PLAIN || vId == M_WOOD || vId == M_FABRIC) {
		vec4 big = triplanar(vWorld, n, 0.31), fine = triplanar(vWorld, n, 2.7);
		float grime = smoothstep(0.35, 0.75, big.r * 0.7 + fine.g * 0.3);
		if (vId == M_CONCRETE) {
			// Stains that ran down from every ledge, a dark band where the street splashes, seams between the panels.
			float runs = smoothstep(0.45, 0.8, texture(uNoise, vec2(suv.x * 1.7, suv.y * 0.06)).g);
			float splash = smoothstep(1.4, 0.0, vWorld.y);
			// (indoors no rain runs down it: a few faint marks under the ceiling, the dirt of hands and bags lower down)
			if (isIndoors) {
				float height = vWorld.y < 3.5 ? vWorld.y : mod(vWorld.y - 3.6, 3.1) + 0.1;
				runs *= 0.22 * smoothstep(1.6, 3.0, height) * (1.0 - up);
				splash = 0.35 * smoothstep(0.5, 0.1, height) * (1.0 - up) + 0.3 * smoothstep(0.5, 0.8, big.r) * smoothstep(1.7, 1.0, height) * (1.0 - up);
			}
			vec2 panel = abs(fract(suv / vec2(1.8, 3.1)) - 0.5);
			float seam = (1.0 - up) * smoothstep(0.494, 0.499, max(panel.x, panel.y));
			s.albedo = base * (0.62 + 0.5 * big.g) * (1.0 - 0.45 * runs) * (1.0 - 0.4 * splash) * (1.0 - 0.6 * seam);
			s.albedo = mix(s.albedo, vec3(0.03, 0.035, 0.025), 0.35 * grime * runs);
			s.roughness = mix(0.9, 0.75, fine.r);
			s.normal = normalize(n + (t * (fine.g - 0.5) + b * (fine.r - 0.5)) * 0.25);
		} else if (vId == M_WOOD) {
			float grain = texture(uNoise, vec2(dot(vLocal, t) * 6.0 + vB.x, vLocal.y * 0.35)).g;
			s.albedo = base * (0.55 + 0.9 * grain) * (1.0 - 0.3 * grime);
			s.roughness = 0.5 + 0.3 * grain;
			if (up > 0.7 && isIndoors) {
				// A floor of boards: 9 cm strips, their ends staggered, each a little off in tone, a dark line between them.
				vec2 q = vec2(vWorld.x / 0.09, vWorld.z / 0.9);
				q.y += hash11(floor(q.x)) * 3.0;
				vec2 f = fract(q), w = fwidth(q) + vec2(0.03, 0.004);
				float joint = smoothstep(0.0, w.x, f.x) * smoothstep(0.0, w.x, 1.0 - f.x) * smoothstep(0.0, w.y, f.y) * smoothstep(0.0, w.y, 1.0 - f.y);
				float board = hash21(floor(q));
				float fibre = texture(uNoise, vec2(vWorld.x * 9.0 + board * 7.0, vWorld.z * 0.6)).g;
				s.albedo = base * (0.72 + 0.4 * board) * (0.8 + 0.4 * fibre) * mix(0.35, 1.0, joint);
				s.roughness = mix(0.7, 0.24 + 0.2 * fibre, joint);
				s.normal = normalize(n + vec3((0.5 - f.x) * (1.0 - joint), 0.0, 0.0) * 0.5);
			}
		} else if (vId == M_FABRIC) {
			float weave = texture(uNoise, suv * 14.0).a;
			s.albedo = base * (0.8 + 0.3 * weave) * (1.0 - 0.25 * grime);
			s.roughness = 0.85;
		} else {
			// Paint, plastic or bare metal, none of it new: metal is brushed and fingered (its sheen varies in streaks),
			// paint is chipped at the high spots down to a darker primer, plastic is scratched; dust lies on what faces up.
			// (indoors things are kept clean: a shop's fittings are wiped every night, only a little worn)
			float weather = isIndoors ? 0.2 : 1.0;
			vec4 hair = triplanar(vWorld, n, 13.0);
			float scratch = smoothstep(0.8, 0.92, hair.g) * mix(0.5, 1.0, weather);
			float chips = smoothstep(0.8, 0.9, big.b * 0.55 + fine.b * 0.45) * (1.0 - s.metallic) * step(0.3, vMaterial.x) * step(0.5, weather);
			float dust = up * (0.35 + 0.65 * big.r) * (1.0 - wet) * weather;
			s.albedo = base * (1.0 - 0.3 * grime * weather * (1.0 - s.metallic)) * (1.0 - 0.03 * weather + 0.06 * weather * fine.r + 0.02 * (fine.r - 0.5));
			s.albedo = mix(s.albedo, s.albedo * 0.3 + 0.03, chips * 0.7);
			s.albedo = mix(s.albedo, vec3(0.32, 0.3, 0.27), dust * 0.22);
			float streaks = texture(uNoise, vec2(dot(vLocal, t) * 0.7, dot(vLocal, b) * 9.0)).g;
			float worn = mix(0.3, 1.0, weather);
			s.roughness = clamp(s.roughness + ((fine.g - 0.5) * 0.12 + s.metallic * (streaks - 0.5) * 0.3 + scratch * 0.18) * worn + chips * 0.3 + dust * 0.25, 0.05, 1.0);
			// Beads of water on smooth paint and metal.
			float beads = smoothstep(0.72, 0.8, triplanar(vWorld, n, 9.0).b) * wet * (1.0 - step(0.6, s.roughness));
			s.normal = normalize(n + (t * (fine.r - 0.5) + b * (fine.g - 0.5)) * (0.06 * worn + 0.5 * beads));
		}
		float porous = vId == M_PLAIN ? 0.25 * (1.0 - s.metallic) : 1.0;
		s.albedo *= mix(1.0, 0.6, soak * porous);
		s.roughness = mix(s.roughness, min(s.roughness, vId == M_FABRIC ? 0.5 : 0.22), soak);
		return s;
	}

	if (vId == M_TILE) {
		// Small glazed tiles, the skin of half the buildings in Tokyo: each a little off in colour and in tilt.
		// (a shop's floor: big 30 cm vinyl-ceramic squares, laid straight, thin grout, polished)
		bool shopFloor = up > 0.7 && isIndoors;
		vec2 size = shopFloor ? vec2(0.3) : vec2(0.108, 0.060);
		vec2 q = suv / size;
		if (!shopFloor) q.x += 0.5 * mod(floor(q.y), 2.0);
		vec2 id = floor(q), f = fract(q);
		float tone = hash21(id + vB.x);
		vec2 grout = shopFloor ? vec2(0.012) : vec2(0.06, 0.1);
		vec2 edge = smoothstep(vec2(0.0), grout, f) * smoothstep(vec2(0.0), grout, 1.0 - f);
		if (shopFloor) {
			float pixel = max(fwidth(q.x), fwidth(q.y));
			vec2 g = smoothstep(vec2(0.0), vec2(0.012 + pixel), f) * smoothstep(vec2(0.0), vec2(0.012 + pixel), 1.0 - f);
			vec4 big = triplanar(vWorld, n, 0.35), fleck = texture(uNoise, vWorld.xz * 6.0);
			float scuffs = smoothstep(0.6, 0.85, texture(uNoise, vWorld.xz * vec2(0.4, 1.6)).g) * 0.5;
			// (each tile a touch different, a faint speckle in the glaze, scuffs where people walk)
			s.albedo = mix(base * 0.55, base * (0.95 + 0.08 * tone) * (0.97 + 0.04 * fleck.a) * (1.0 - 0.06 * big.r) * (1.0 - 0.08 * scuffs), g.x * g.y);
			s.normal = normalize(n + (t * (0.5 - f.x) + b * (0.5 - f.y)) * (1.0 - g.x * g.y) * 0.3);
			s.roughness = mix(0.6, 0.22 + 0.1 * big.g + 0.15 * scuffs, g.x * g.y);
			// (wet footprints by the door: darker, and a mirror where the water stands)
			s.albedo *= mix(1.0, 0.72, wet);
			s.roughness = mix(s.roughness, 0.05, wet);
			return s;
		}
		float face = edge.x * edge.y * smoothstep(55.0, 25.0, dist) + smoothstep(25.0, 55.0, dist);
		vec4 big = triplanar(vWorld, n, 0.23);
		float runs = smoothstep(0.5, 0.85, texture(uNoise, vec2(suv.x * 1.3, suv.y * 0.05)).g);
		s.albedo = mix(base * 0.25, base * (0.75 + 0.5 * tone), face) * (0.7 + 0.4 * big.r) * (1.0 - 0.35 * runs);
		vec2 tilt = (hash22(id + 7.0) - 0.5) * 0.018 * smoothstep(40.0, 10.0, dist);
		s.normal = normalize(n + t * tilt.x + b * tilt.y + (t * (0.5 - f.x) + b * (0.5 - f.y)) * (1.0 - face) * 0.6);
		s.roughness = mix(0.6, mix(0.16, 0.08, soak), face);
		return s;
	}

	if (vId == M_RIBBED) {
		// Roll-up shutters and corrugated sheet: ribs across v.
		float ribs = vUv.y * (vB.w > 1.0 ? vB.w : 24.0), phase = fract(ribs);
		float bend = cos(phase * 2.0 * PI);
		vec4 big = triplanar(vWorld, n, 0.4), fine = triplanar(vWorld, n, 3.0);
		float rust = smoothstep(0.6, 0.85, big.r * 0.6 + fine.g * 0.4 + 0.25 * smoothstep(1.2, 0.0, vWorld.y));
		s.albedo = base * (0.8 + 0.2 * hash11(floor(ribs))) * (0.75 + 0.25 * bend);
		s.albedo = mix(s.albedo, vec3(0.16, 0.07, 0.03), rust * 0.7);
		s.normal = normalize(n + b * sin(phase * 2.0 * PI) * 0.55);
		s.roughness = mix(mix(0.5, 0.28, soak), 0.85, rust);
		s.metallic = mix(s.metallic, 0.0, rust);
		s.ao *= 0.75 + 0.25 * bend;
		return s;
	}

	if (vId == M_SIGN || vId == M_SCREEN) {
		vec2 uv = vUv;
		float intensity = vB.y * flicker(vB.x, time);
		vec3 light;
		if (vId == M_SCREEN) {
			// An LED wall: the picture scrolls, the diodes show when the camera is near.
			vec2 grid = vec2(vB.w);
			if (vB.w < 0.0) { uv.x = fract(uv.x * 0.34 + time * 0.045 + vB.x); grid = vec2(-vB.w * 3.0, -vB.w * 0.1875); }
			else uv.y = fract(uv.y + floor(time * 0.2 + vB.x * 5.0) * 0.5 * step(0.5, fract(time * 0.05 + vB.x)));
			vec2 cell = uv * grid;
			light = texture(uAtlas, vA.xy + (floor(cell) + 0.5) / grid * vA.zw).rgb;
			vec2 dotUv = fract(cell) - 0.5;
			float fw = max(fwidth(cell.x), fwidth(cell.y));
			float diode = mix(smoothstep(0.48, 0.25, length(dotUv)) * 1.9, 1.0, smoothstep(0.25, 0.7, fw));
			light *= diode * (0.9 + 0.1 * sin(uv.y * 40.0 - time * 6.0));
		} else light = texture(uAtlas, vA.xy + uv * vA.zw).rgb;
		s.emissive = light * intensity;
		s.albedo = vec3(0.04) + light * 0.15;
		s.roughness = mix(0.35, 0.12, soak);
		s.metallic = 0.0;
		// Drops on the face of the sign.
		vec4 fine = triplanar(vWorld, n, 6.0);
		s.normal = normalize(n + (t * (fine.r - 0.5) + b * (fine.g - 0.5)) * 0.12 * wet);
		return s;
	}

	if (vId == M_GLASS) {
		// Glass as a solid thing (a bottle, a door's light): dark, smooth, beaded with rain where rain reaches it. The
		// panes of windows are not drawn here but after everything solid (glass.frag): what is behind them is real.
		s.albedo = base * 0.3;
		s.roughness = 0.05;
		s.metallic = 0.0;
		vec4 drops = texture(uNoise, vec2(suv.x * 5.0, suv.y * 1.2 + time * 0.03));
		float bead = smoothstep(0.7, 0.82, texture(uNoise, suv * 7.0).b);
		s.normal = normalize(n + (t * (drops.r - 0.5) + b * (drops.g - 0.5)) * (0.03 + 0.3 * bead) * wet);
		return s;
	}

	if (vId == M_FACADE) {
		// A tower seen from far away: a grid of windows, some lit, on a dark wall. No geometry, no interior: at this
		// distance a window is a few pixels.
		vec2 q = suv / vec2(1.7, 3.3);
		vec2 id = floor(q), f = fract(q);
		float seed = hash21(id + vB.x * 91.0);
		float glass = step(0.14, f.x) * step(f.x, 0.86) * step(0.2, f.y) * step(f.y, 0.72) * (1.0 - up);
		float floorLit = step(0.82, hash11(id.y * 7.3 + vB.x * 13.0));          // whole floors of offices working late
		float lit = step(seed, 0.12 + 0.4 * floorLit);
		vec3 tone = mix(vec3(1.0, 0.66, 0.34), vec3(0.72, 0.86, 1.0), step(0.5, fract(seed * 7.0 + floorLit * 0.3)));
		s.albedo = mix(base * 0.5 * (0.7 + 0.5 * triplanar(vWorld, n, 0.05).r), vec3(0.03), glass);
		s.roughness = mix(0.75, 0.08, glass);
		s.emissive = tone * glass * lit * (0.3 + hash11(seed * 31.0)) * 0.5;
		return s;
	}

	if (vId == M_PAINTED) {
		// A painted wall indoors, matt emulsion: the orange peel a roller leaves, scuffs where bags and shoulders rub,
		// a darker band of dirt above the skirting.
		vec4 peel = triplanar(vWorld, n, 9.0), big = triplanar(vWorld, n, 0.45), mid = triplanar(vWorld, n, 2.1);
		// (height above this storey's floor: the ground floor's is 0.1, the others 3.1 apart from 3.6 up)
		float height = vWorld.y < 3.5 ? vWorld.y : mod(vWorld.y - 3.6, 3.1) + 0.1;
		const float FLOOR_Y = 0.1;
		float scuff = smoothstep(0.55, 0.8, texture(uNoise, vec2(suv.x * 0.6, suv.y * 3.0)).g) * smoothstep(1.5, 0.7, height) * smoothstep(0.2, 0.5, height);
		float grime = smoothstep(0.45, 0.0, height - FLOOR_Y) * (0.5 + 0.5 * big.r) * step(abs(n.y), 0.5);
		// (clean paint: the texture is the roller's stipple, at low contrast, and a faint unevenness of the coat over
		// metres; the dirt is only where dirt gathers, above the skirting and where shoulders rub)
		float roller = peel.a * 0.6 + mid.g * 0.4;
		s.albedo = base * (0.975 + 0.035 * roller) * (0.985 + 0.03 * big.g) * (1.0 - 0.18 * grime) * (1.0 - 0.06 * scuff);
		s.normal = normalize(n + (t * (peel.r - 0.5) + b * (peel.g - 0.5)) * 0.02);
		s.roughness = clamp(0.7 + 0.06 * mid.g - 0.1 * scuff, 0.55, 0.9);       // (matt: no mirror image, a soft sheen)
		return s;
	}

	if (vId == M_VINYL) {
		// A stool's seat: vinyl over foam, a fine pebbled grain, a piped welt round its edge, a seam where the top meets
		// the side, the top worn a little glossier where people sit, soft creases down the side.
		float r = length(vLocal.xz), y = vLocal.y;
		vec4 grain = texture(uNoise, vLocal.xz * 31.0 + vec2(y * 17.0, vB.x)), fine = texture(uNoise, vec2(atan(vLocal.z, vLocal.x) * 3.0, y * 9.0) + vB.x);
		float welt = smoothstep(0.007, 0.0, abs(y - 0.645)) * step(0.16, r);
		float seam = smoothstep(0.004, 0.0, abs(r - 0.152)) * step(0.682, y);
		float creases = up < 0.5 ? smoothstep(0.55, 0.85, fine.g) : 0.0;
		float seat = smoothstep(0.13, 0.0, r) * step(0.69, y);
		s.albedo = base * (0.9 + 0.12 * grain.a) * (1.0 - 0.35 * welt - 0.45 * seam - 0.15 * creases);
		s.normal = normalize(n + (t * (grain.r - 0.5) + b * (grain.g - 0.5)) * 0.08 + b * (welt * 0.6) + t * (fine.r - 0.5) * creases * 0.5);
		s.roughness = clamp(0.42 + 0.12 * grain.b - 0.14 * seat + 0.2 * seam, 0.25, 0.8);
		s.metallic = 0.0;
		return s;
	}

	if (vId == M_CERAMIC) {
		// Glazed stoneware (a lathe: u round it, v down the profile from the foot over the rim to the middle): a glaze a
		// touch uneven, a band of the red key pattern under the rim outside, a red line inside it, the foot unglazed.
		float u = vUv.x, v = vUv.y;
		vec4 peel = texture(uNoise, vec2(u * 7.0, v * 3.0) + vB.x);
		float pixel = max(fwidth(v), 1e-4);
		float band = smoothstep(0.545 - pixel, 0.545 + pixel, v) * smoothstep(0.675 + pixel, 0.675 - pixel, v);
		// The key pattern (raimon): a square spiral, repeated round the bowl.
		vec2 k = vec2(fract(u * 22.0), (v - 0.545) / 0.13);
		vec2 c = abs(k - 0.5);
		float ring = step(max(c.x, c.y), 0.42) - step(max(c.x, c.y), 0.3) + step(max(c.x, c.y), 0.18) - step(max(c.x, c.y), 0.08);
		float gap = step(abs(k.x - 0.62), 0.07) * step(k.y, 0.5);
		float key = band * saturate(ring - gap * 2.0) * smoothstep(1.5, 0.5, fwidth(u * 22.0) * 4.0);
		float line = smoothstep(0.012 + pixel, 0.012 - pixel * 0.5, abs(v - 0.42));
		float foot = smoothstep(0.86, 0.9, v);
		vec3 red = vec3(0.55, 0.06, 0.04);
		s.albedo = base * (0.96 + 0.06 * peel.r);
		s.albedo = mix(s.albedo, red, max(key, line) * 0.92);
		s.albedo = mix(s.albedo, base * vec3(0.75, 0.7, 0.62), foot);
		s.normal = normalize(n + (t * (peel.g - 0.5) + b * (peel.r - 0.5)) * 0.03);
		s.roughness = mix(0.1 + 0.06 * peel.b, 0.7, foot);
		s.metallic = 0.0;
		return s;
	}

	if (vId == M_TATAMI) {
		// Tatami: mats of woven rush 0.88 by 1.76 m, laid in pairs turned against each other, each bound along its long
		// sides with a dark cloth border. The weave is fine ribs across the mat; it shines along them and is matt across.
		vec2 pair = floor(vWorld.xz / 1.76);
		bool turned = mod(pair.x + pair.y, 2.0) > 0.5;
		vec2 m = fract(vWorld.xz / 1.76) * 1.76;
		if (turned) m = m.yx;
		float across = fract(m.x / 0.88) * 0.88, pixel = fwidth(vWorld.x) + fwidth(vWorld.z);
		float border = 1.0 - smoothstep(0.03, 0.03 + pixel, min(across, 0.88 - across));
		float rib = sin(m.y * 2.0 * PI / 0.004), fade = smoothstep(0.004, 0.0012, pixel);
		vec4 big = texture(uNoise, vWorld.xz * 0.6), fine = texture(uNoise, vWorld.xz * vec2(turned ? 3.0 : 40.0, turned ? 40.0 : 3.0));
		float mat = hash21(pair * 2.0 + floor(vec2(m.x / 0.88, 0.0)) + (turned ? 7.0 : 0.0));
		vec3 rush = base * (0.86 + 0.2 * mat) * (0.9 + 0.14 * fine.g) * (0.94 + 0.1 * big.r) * (1.0 + 0.06 * rib * fade);
		s.albedo = mix(rush, vec3(0.035, 0.05, 0.04) * (0.8 + 0.4 * fine.a), border);
		vec3 along = turned ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0);
		s.normal = normalize(n + along * rib * 0.22 * fade * (1.0 - border));
		s.roughness = mix(0.62 + 0.12 * fine.r, 0.85, border);
		s.metallic = 0.0;
		return s;
	}

	if (vId == M_RUG) {
		// Carpet tiles, as offices have: half-metre squares of looped pile, each laid a quarter turn from its neighbour
		// (the nap catches the light differently), a hair of a gap between them, worn paths, the odd stain.
		vec2 q = vWorld.xz / 0.5, id = floor(q), f = fract(q);
		float turn = mod(id.x + id.y, 2.0);
		vec4 pile = texture(uNoise, vWorld.xz * 23.0), big = texture(uNoise, vWorld.xz * 0.27);
		float pixel = max(fwidth(q.x), fwidth(q.y));
		float gap = smoothstep(0.0, 0.006 + pixel, f.x) * smoothstep(0.0, 0.006 + pixel, 1.0 - f.x) * smoothstep(0.0, 0.006 + pixel, f.y) * smoothstep(0.0, 0.006 + pixel, 1.0 - f.y);
		float loops = sin((turn > 0.5 ? vWorld.x : vWorld.z) * 2.0 * PI / 0.006) * smoothstep(0.006, 0.0015, fwidth(vWorld.x) + fwidth(vWorld.z));
		float stain = smoothstep(0.78, 0.9, big.b * 0.7 + texture(uNoise, vWorld.xz * 1.3).r * 0.3);
		float worn = smoothstep(0.45, 0.8, big.r);
		s.albedo = base * (0.86 + 0.1 * turn) * (0.8 + 0.4 * pile.a) * (1.0 + 0.05 * loops) * mix(0.55, 1.0, gap) * (1.0 - 0.3 * stain) * (1.0 - 0.12 * worn);
		s.normal = normalize(n + vec3(pile.r - 0.5, 0.0, pile.g - 0.5) * 0.45);
		s.roughness = 0.93 - 0.08 * worn;
		s.metallic = 0.0;
		return s;
	}

	if (vId == M_CARPET) {
		// An arcade's carpet: loud diamonds and confetti on a dark pile, worn where people walk.
		vec2 q = vWorld.xz * 1.6;
		vec2 cell = floor(q), f = fract(q) - 0.5;
		float diamond = smoothstep(0.42, 0.38, abs(f.x) + abs(f.y)) - smoothstep(0.3, 0.26, abs(f.x) + abs(f.y));
		vec3 bit = hash31(hash21(cell) * 71.0);
		vec2 d = fract(q * 3.0 + bit.xy) - 0.5;
		float confetti = smoothstep(0.16, 0.12, max(abs(d.x), abs(d.y) * 2.5)) * step(0.6, hash21(floor(q * 3.0 + bit.xy)));
		vec4 pile = texture(uNoise, vWorld.xz * 9.0);
		float worn = smoothstep(0.4, 0.75, texture(uNoise, vWorld.xz * 0.21).r);
		s.albedo = base * (0.7 + 0.5 * pile.a);
		s.albedo = mix(s.albedo, mix(vec3(0.5, 0.08, 0.3), vec3(0.05, 0.35, 0.45), step(0.5, bit.z)), diamond * 0.8);
		s.albedo = mix(s.albedo, bit * vec3(0.9, 0.7, 0.2) + 0.1, confetti * 0.8) * (1.0 - 0.35 * worn);
		s.normal = normalize(n + vec3(pile.r - 0.5, 0.0, pile.g - 0.5) * 0.5);
		s.roughness = 0.95;
		return s;
	}

	if (vId == M_EMISSIVE) {
		float on = 1.0;
		if (vB.w > 0.5) on = step(0.5, fract(time * vB.w * 0.5 + vB.x));                  // blinking: beacons, indicators
		else if (vB.w < -0.5) on = 0.6 + 0.4 * sin(time * 3.0 - vLocal.x * 6.0 - vLocal.y * 6.0 + vB.x * 6.0); // chasing strips
		s.emissive = base * max(vB.y, 0.0) * on * flicker(vB.x + 0.31, time);
		s.albedo = base * 0.2;
		s.roughness = 0.3;
		return s;
	}

	if (vId == M_BAG) {
		// Rubbish bags: thin plastic, pulled tight in creases.
		vec4 w1 = triplanar(vLocal * 1.0 + vB.x, n, 2.3), w2 = triplanar(vLocal + vB.x, n, 6.1);
		float crease = abs(w1.r - 0.5) * 2.0;
		s.albedo = base * (0.6 + 0.5 * crease);
		s.normal = normalize(n + (t * (w1.g - 0.5) + b * (w1.r - 0.5)) * 1.3 + (t * (w2.r - 0.5) + b * (w2.g - 0.5)) * 0.6);
		s.roughness = mix(0.32, 0.14, wet);
		return s;
	}

	if (vId == M_POSTER || vId == M_PAINT) {
		vec4 texel = texture(uAtlas, vA.xy + vUv * vA.zw);
		vec4 fine = texture(uNoise, suv * 2.3);
		if (vId == M_PAINT) {
			float worn = smoothstep(0.3, 0.55, fine.g + texture(uNoise, suv * 9.0).a * 0.25);
			if (texel.a * worn < 0.5) discard;
			s.albedo = vec3(0.5, 0.5, 0.46) * (0.7 + 0.3 * fine.r) * mix(1.0, 0.7, wet);
			s.roughness = mix(0.8, 0.3, wet);
			return s;
		}
		s.albedo = texel.rgb * (0.75 + 0.25 * fine.r) * mix(1.0, 0.7, soak);
		// Cloth and paper hang in folds.
		float fold = sin(vUv.x * vB.w + sin(vUv.y * 2.0 + vB.x) * 1.5);
		s.normal = normalize(n + t * fold * 0.35 * step(0.5, vB.w));
		s.albedo *= 0.8 + 0.2 * fold * step(0.5, vB.w);
		s.roughness = mix(0.8, 0.45, soak);
		s.emissive = s.albedo * vB.y;                                    // lit from behind, where a lamp is
		return s;
	}

	if (vId == M_MANHOLE) {
		// Cast iron: rings of studs around a hub.
		vec2 d = vUv - 0.5;
		float r = length(d) * 2.0, a = atan(d.y, d.x);
		float ring = floor(r * 6.0);
		float studs = smoothstep(0.25, 0.15, length(vec2(fract(r * 6.0) - 0.5, fract(a / (2.0 * PI) * (6.0 + ring * 6.0)) - 0.5)));
		float rim = smoothstep(0.86, 0.9, r);
		s.albedo = vec3(0.09, 0.085, 0.08) * (0.6 + 0.6 * studs) * (1.0 - 0.5 * rim * step(r, 0.94));
		s.normal = normalize(n + (t * d.x + b * d.y) * (studs - 0.5) * 1.5 * step(r, 0.86));
		s.roughness = mix(0.6, mix(0.3, 0.1, studs), wet);
		s.metallic = 0.85;
		s.ao *= 0.6 + 0.4 * studs;
		return s;
	}

	return s;
}
