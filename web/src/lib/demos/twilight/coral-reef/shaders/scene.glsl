// What the shaders of the scene pass share besides common.glsl: the textures, and the light that reaches a surface.

layout(set = 0, binding = 1) uniform sampler2D uDetail;          // tiling noise: fractal, cells, cell borders, coarse fractal
layout(set = 0, binding = 2) uniform sampler2D uCaustics;        // the caustic pattern (tiling, mean 1)
layout(set = 0, binding = 3) uniform sampler2DShadow uShadow;    // the sun's static shadow map of the reef
layout(set = 0, binding = 4) uniform sampler2D uTerrain;         // r: height of the seabed, g: reef mask
layout(set = 0, binding = 6) uniform sampler2D uNormals;         // slopes of two tiling height fields: rg rough stone, ba polyps
layout(set = 0, binding = 7) uniform sampler2D uMaze;            // r: brain-coral labyrinth, gb: its slopes, a: spots
layout(set = 0, binding = 9) uniform sampler2D uHistory;         // last frame's picture (for what the surface mirrors)
layout(set = 0, binding = 11) uniform sampler2D uPreviousDepth;  // last frame's depth buffer (for the same)
layout(set = 0, binding = 10) uniform sampler2DShadow uKelpShadow;   // the kelp's shadow, redrawn every frame as it sways

// The diver's lights: two video lamps by the camera. They reach a few metres, and within that they give back the
// reds the water has taken from the sunlight.
const vec3 LAMP = vec3(1.0, 0.93, 0.84) * 7.0;

/**
 * The sun's light at `p` that nothing blocks: the reef and what is built on it (a map drawn once) and the kelp and the
 * animals (a map redrawn as they move). A wide, soft edge: five taps of the first and three of the second on a disc
 * turned differently in every pixel and frame. `own` is how far along the sun's rays a thing ignores the moving map's
 * shadows (kelp, so that a blade is not shaded by the coarse stand-in of itself that the map holds).
 * Also returns `canopy`: the same maps read very wide, a measure of how much of the water overhead is open.
 */
float sunShadow(vec3 p, vec3 n, float own, out float canopy) {
	canopy = 1.0;
	vec4 s = G.sunViewProj * vec4(p + n * 0.05, 1.0);
	vec2 uv = s.xy * 0.5 + 0.5;
	if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return 1.0;
	float z = s.z - 0.0012;
	float spin = dither(gl_FragCoord.xy) * 6.2831853;
	float lit = 0.0, moving = 0.0, wide = 0.0;
	for (int i = 0; i < 5; i++) {
		float a = spin + float(i) * 2.39996;
		vec2 at = vec2(cos(a), sin(a)) * sqrt((float(i) + 0.5) / 5.0);
		lit += texture(uShadow, vec3(uv + at * 3.6 / 2048.0, z));
		if ((i & 1) == 0) moving += texture(uKelpShadow, vec3(uv + at * 3.2 / 2048.0, z - own));
		if (i == 1 || i == 4) wide += texture(uKelpShadow, vec3(uv + at * 30.0 / 2048.0, z - 0.002)) * texture(uShadow, vec3(uv + at * 30.0 / 2048.0, z - 0.002));
	}
	canopy = wide / 2.0;
	return lit / 5.0 * moving / 3.0;
}

float sunShadow(vec3 p, vec3 n) {
	float canopy;
	return sunShadow(p, n, 0.0, canopy);
}

/**
 * The caustic light at p, relative to the mean (1). The waves focus the sun into a net of bright lines a few metres
 * down; deeper, every line has spread (the sun is a disc, the water scatters) and the net blurs into soft patches.
 */
vec3 caustics(vec3 p) {
	vec2 uv = causticUv(p);
	float depth = max(-p.y, 0.0);
	// The blur: three taps on a ring that widens with depth.
	float spread = 0.0009 * depth;
	// Red, green and blue refract a little differently: the lines get coloured fringes.
	vec2 fringe = vec2(0.0010, 0.0006);
	float soft = 0.0;
	for (int i = 0; i < 3; i++) soft += texture(uCaustics, uv + spread * vec2(cos(float(i) * 2.0944 + 0.6), sin(float(i) * 2.0944 + 0.6))).r;
	soft /= 3.0;
	// (The fringes are taken from the unblurred pattern and carried over as differences: two taps instead of eight.)
	float sharp = texture(uCaustics, uv).r;
	vec3 c = max(vec3(soft) + vec3(texture(uCaustics, uv - fringe).r - sharp, 0.0, texture(uCaustics, uv + fringe).r - sharp) * exp(-depth * 0.2), vec3(0.0));
	// A second, larger copy breaks the tiling and gives the light its bright and dim patches.
	c *= 0.6 + 0.4 * texture(uCaustics, uv * 0.31 + 0.37).r;
	// Not yet focused just under the surface; washed out by scattering far down.
	float focus = smoothstep(0.2, 2.0, depth) * exp(-depth * 0.02);
	// (Brighter lines, darker gaps: the dance of light on a shallow reef.)
	c = max(1.0 + (c - 1.0) * 1.5, vec3(0.12));
	return mix(vec3(1.0), c, focus);
}

/**
 * How much of the water overhead a point sees past the reef around it: the seabed's height (a texture) is read a few
 * metres away in four directions, and each neighbour that stands higher hides its share of the sky. This is the
 * occlusion of the large shapes: the foot of a pinnacle, a gully between two bommies.
 */
float skyVisibility(vec3 p) {
	float open = 0.0;
	for (int i = 0; i < 4; i++) {
		float a = float(i) * 1.5708 + 0.4;
		vec2 dir = vec2(cos(a), sin(a));
		// The horizon that way, as the sine of its elevation (nearer on two of the four, further on the others).
		float reach = (i & 1) == 0 ? 1.8 : 4.2;
		float rise = (textureLod(uTerrain, (p.xz + dir * reach) / 112.0 + 0.5, 0.0).r - p.y) / reach;
		open += 1.0 - clamp(rise / sqrt(1.0 + rise * rise), 0.0, 1.0);
	}
	return open * 0.25;
}

// -- physically based shading -------------------------------------------------------------------------------------------
//
// Under water every surface is wet on both sides: the boundary is between water and limestone or tissue, whose
// refractive indices are close, so very little light is mirrored (F0 well under 1 %, against 4 % in air) and almost
// everything is diffuse or passes into the body. Cook-Torrance specular with the GGX distribution; a diffuse term that
// gives up what the specular took; the water column and the sand as the environment, in both; and occlusion at three
// scales (the reef's shape, the colony's own, the pixel's neighbourhood in the screen-space pass).

float ggxDistribution(float nh, float a) {
	float d = nh * nh * (a * a - 1.0) + 1.0;
	return a * a / (PI * d * d);
}

/** Smith's visibility for GGX, height-correlated (Heitz), in Hammon's cheap form. */
float ggxVisibility(float nl, float nv, float a) {
	return 0.5 / max(mix(2.0 * nl * nv, nl + nv, a), 1e-4);
}

/** The environment's specular response, integrated ahead of time (the split sum), as Karis's analytic fit. */
vec3 environmentBrdf(vec3 f0, float roughness, float nv) {
	const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022), c1 = vec4(1.0, 0.0425, 1.04, -0.04);
	vec4 r = roughness * c0 + c1;
	float a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
	vec2 ab = vec2(-1.04, 1.04) * a004 + r.zw;
	return f0 * ab.x + ab.y;
}

/**
 * The surroundings as a light: the radiance arriving at p from direction d. Upward and level it is the water's glow;
 * downward it is the seabed: sunlit sand seen through the water between, which near the bottom is the brightest thing
 * there is, and from a few metres up is a dim blue.
 */
vec3 environment(vec3 p, vec3 d) {
	vec3 water = inscatter(p, d, 40.0);
	if (d.y > -0.05) return water;
	const float SAND = -9.2;
	float down = max(p.y - SAND, 0.2) / max(-d.y, 0.15);            // how far away the sand is, looking this way
	vec3 sand = vec3(0.62, 0.58, 0.48) * (sunAt(SAND) * G.sun.y * 0.7 + skyAt(SAND)) / PI;
	vec3 seabed = sand * transmittance(down) + inscatter(p, d, down);
	return mix(water, seabed, smoothstep(-0.05, -0.35, d.y));
}

/**
 * The light leaving a surface toward the eye.
 *   occlusion  how much of its surroundings the point sees past its own colony (baked by the generators, and the
 *              material's pits and pores)
 *   scatter    how much light passes through the body (soft tissue, thin plates): it wraps around the terminator
 *              and glows where the sun is behind
 *   gloss      1 - roughness, roughly: 0 chalk, 0.5 smooth tissue, 1 slime
 *   own        see sunShadow
 */
vec3 illuminate(vec3 p, vec3 n, vec3 albedo, float occlusion, float scatter, float gloss, float own) {
	vec3 toEye = G.camera.xyz - p;
	float dist = length(toEye);
	vec3 v = toEye / dist;
	float roughness = clamp(1.0 - gloss, 0.14, 1.0);
	float a = roughness * roughness;
	const vec3 F0 = vec3(0.007);
	float nv = max(dot(n, v), 1e-3);
	float ndl = dot(n, G.sun.xyz);
	float nl = max(ndl, 0.0);

	// The sun: what is left of it at this depth, where nothing shades the point, as the waves have focused it. Small
	// hollows that see little of their surroundings see little of the sun either.
	float canopy;
	float shadow = sunShadow(p, n, own, canopy);
	vec3 beam = sunAt(p.y) * shadow * caustics(p) * (0.4 + 0.6 * occlusion);
	vec3 h = normalize(v + G.sun.xyz);
	float nh = max(dot(n, h), 0.0), vh = max(dot(v, h), 0.0);
	vec3 fresnel = F0 + (1.0 - F0) * pow(1.0 - vh, 5.0);
	vec3 specular = beam * nl * fresnel * min(ggxDistribution(nh, a) * ggxVisibility(nl, nv, a), 60.0);
	// Soft bodies let the light wrap around them.
	float wrap = scatter * 0.5;
	float wrapped = clamp((ndl + wrap) / (1.0 + wrap), 0.0, 1.0);
	vec3 diffuse = beam * wrapped * (1.0 - fresnel) / PI;

	// The surroundings as a light. Their diffuse light is nearly a function of one thing, how far the normal points up:
	// the water's glow from above (most), from the sides, and the sand's from below. So two looks at the surroundings,
	// straight up and straight down, and a blend between them by the normal (a two-term harmonic fit), stand for the
	// integral over the hemisphere. What hides the surroundings: the reef's large shapes (skyVisibility), kelp and
	// structures overhead (canopy), the colony itself.
	vec3 fromAbove = environment(p, vec3(0.0, 1.0, 0.0)), fromBelow = environment(p, vec3(0.0, -1.0, 0.0));
	float up = 0.5 + 0.5 * n.y;
	vec3 around = mix(fromBelow, fromAbove, up * up) * 0.62 + (fromAbove + fromBelow) * 0.10;
	float open = (0.25 + 0.75 * occlusion) * mix(1.0, skyVisibility(p), 0.75) * (0.45 + 0.55 * canopy);
	vec3 ambient = around * open;                                    // (irradiance / pi)
	// The mirror image: of the same two, by where the mirrored ray points (few things down here are smooth enough to
	// show more).
	float mirroredUp = 0.5 + 0.5 * reflect(-v, n).y;
	vec3 envSpecular = mix(mix(fromBelow, fromAbove, mirroredUp), around, roughness) * environmentBrdf(F0, roughness, nv);
	float specularOpen = clamp(pow(nv + open, exp2(-16.0 * roughness - 1.0)) - 1.0 + open, 0.0, 1.0);

	// Thin, soft bodies glow where the sun is behind them, in their own colour: stronger looking toward the sun.
	float toward = pow(max(dot(-v, G.sun.xyz), 0.0), 3.0);
	vec3 through = beam * scatter * (0.35 + 0.9 * toward) * clamp(0.3 - ndl, 0.0, 1.0) * albedo * albedo / PI;

	// The diver's lamps, from the eye: their light pays the water twice, out and back, and falls off with the square
	// of the distance (lamps on arms: nothing is nearer to them than an arm's length).
	float reach = max(dist, 1.2);
	vec3 lamp = LAMP * exp(-ABSORB * dist * 2.0) / (reach * reach) * (0.3 + 0.7 * occlusion);
	vec3 lampSpecular = lamp * fresnel.x * min(ggxDistribution(nv, a) * ggxVisibility(nv, nv, a), 30.0) * nv;

	return albedo * (diffuse + ambient + lamp * nv / PI) + through + specular + envSpecular * specularOpen + lampSpecular;
}

vec3 illuminate(vec3 p, vec3 n, vec3 albedo, float occlusion, float scatter, float gloss) {
	return illuminate(p, n, albedo, occlusion, scatter, gloss, 0.0);
}

/** Tilts the normal by slopes read from a texture projected along the three axes (no tangents, no seams). */
vec3 detailNormal(sampler2D slopes, bool second, vec3 p, vec3 n, float scale, float strength) {
	vec3 w = pow(abs(n), vec3(4.0));
	w /= w.x + w.y + w.z;
	vec4 x4 = texture(slopes, p.zy * scale), y4 = texture(slopes, p.xz * scale), z4 = texture(slopes, p.xy * scale);
	vec2 x = (second ? x4.ba : x4.rg) * 2.0 - 1.0, y = (second ? y4.ba : y4.rg) * 2.0 - 1.0, z = (second ? z4.ba : z4.rg) * 2.0 - 1.0;
	vec3 tilt = w.x * vec3(0.0, x.y, x.x) + w.y * vec3(y.x, 0.0, y.y) + w.z * vec3(z.x, z.y, 0.0);
	return normalize(n - strength * tilt);
}

/** A texture projected along the three axes and blended by the normal. */
vec4 triplanar(sampler2D tex, vec3 p, vec3 n, float scale) {
	vec3 w = pow(abs(n), vec3(4.0));
	w /= w.x + w.y + w.z;
	return texture(tex, p.zy * scale) * w.x + texture(tex, p.xz * scale) * w.y + texture(tex, p.xy * scale) * w.z;
}
