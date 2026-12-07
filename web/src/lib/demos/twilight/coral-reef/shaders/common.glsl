// Shared by every shader of the reef: the per-frame uniforms and the optics of sea water.

layout(set = 0, binding = 0, std140) uniform Globals {
	mat4 viewProj;
	mat4 invViewProj;
	mat4 sunViewProj;   // world -> the static shadow map
	vec4 camera;        // xyz: eye, w: time (s)
	vec4 sun;           // xyz: toward the sun as light travels under water (refracted), w: its strength
	vec4 sunAir;        // xyz: toward the sun above the surface
	vec4 screen;        // xy: size of the scene image in pixels, zw: 1 / size
	vec4 surge;         // xy: swell(TIME), z: quality (0, 1), w: frame time (s)
	vec4 lens;          // x: focus distance (m), y: blur strength, z: exposure, w: frame number
	vec4 counts;        // x: fish, y: marine snow, z: bubbles, w: 1 when last frame's picture can be reused (TAA)
	vec4 planes;        // x: near, y: far (m), z: debug view, w: 1 + the kind of fish held before the lens (0: none)
	vec4 schools[8];    // xyz: where each school of fish is heading, w: its radius
	mat4 reproject;     // from this frame's clip space to last frame's (without its jitter)
	vec4 jitter;        // xy: this frame's sub-pixel offset of the picture, in uv; zw: 1 / size of the resolved picture
} G;

#define TIME G.camera.w
const float PI = 3.14159265;

// -- sea water ----------------------------------------------------------------------------------------------------------
//
// Light in water, per metre and per colour (red, green, blue), for the clearest tropical water, a lagoon over white
// sand (Jerlov's type I, visibility thirty metres and more; the red a little kinder than measured, as a camera's white
// balance is). Green is taken hardly more than blue: that is what makes such water turquoise.
//   ABSORB   what the water takes: red within a few metres, green slowly, blue least.
//   SCATTER  what it sends off in another direction: nearly the same at every colour.
// Every path of light pays both: the sun's way down to a thing, and the way from the thing to the eye.
const vec3 ABSORB = vec3(0.095, 0.020, 0.017);
const vec3 SCATTER = vec3(0.0055, 0.0085, 0.0095);
const vec3 EXTINCTION = ABSORB + SCATTER;
// Light on its way down fades more slowly than a beam does: most of what is scattered still goes down (the diffuse
// attenuation coefficient, K_d).
const vec3 DOWNWELLING = ABSORB + 0.3 * SCATTER;
// The sun's irradiance just under the surface, across its rays; 0.975 is what a smooth surface lets in (Fresnel) with
// the sun this high.
const vec3 SUNLIGHT = vec3(1.0, 0.97, 0.90) * 17.0 * 0.975;
// The sky's light through the surface, on a level plane.
const vec3 SKYLIGHT = vec3(0.55, 0.78, 1.0) * 3.0;
// Light scattered once is scattered again: for the water's diffuse glow all the orders are lumped into this factor.
const float MULTIPLE_SCATTERING = 3.4;

/** The sun's direct light at height y (y < 0 under water), across its rays. */
vec3 sunAt(float y) {
	return SUNLIGHT * G.sun.w * exp(DOWNWELLING * min(y, 0.0) / max(G.sun.y, 0.3));
}

/**
 * The diffuse light coming down at height y: the sky's, and what the water has scattered out of the sun's beam on
 * the way (more of it the deeper, until absorption wins).
 */
vec3 skyAt(float y) {
	float depth = max(-y, 0.0);
	vec3 fromBeam = SUNLIGHT * G.sun.w * G.sun.y * (1.0 - exp(-SCATTER * depth * 2.5));
	return (SKYLIGHT * G.sun.w + fromBeam) * exp(-DOWNWELLING * depth * 1.15);
}

float henyey(float cosine, float g) {
	float d = 1.0 + g * g - 2.0 * g * cosine;
	return (1.0 - g * g) / (4.0 * PI * d * sqrt(d));
}

/**
 * How much of the light scattered at a point goes off at the angle whose cosine is given. Sea water scatters
 * overwhelmingly forward (a Henyey-Greenstein lobe, g = 0.85), with a little thrown back.
 */
float waterPhase(float cosine) {
	return 0.80 * henyey(cosine, 0.80) + 0.20 * henyey(cosine, 0.25);
}

/**
 * The water's diffuse glow along a ray of length `dist` from `ro`: light that has been scattered many times and
 * arrives from everywhere, most from above. The water at height y is lit by skyAt(y), which falls off exponentially
 * with depth, and what it sends is dimmed by exp(-sigma s) on the way to the eye, so with y = ro.y + rd.y s the
 * integral over s has a closed form: looking up it is bright, looking down dark.
 */
vec3 ambientInscatter(vec3 ro, vec3 rd, float dist) {
	vec3 k = max(EXTINCTION - DOWNWELLING * 1.15 * rd.y, vec3(0.004));
	return SCATTER * MULTIPLE_SCATTERING / (4.0 * PI) * skyAt(ro.y) * (1.0 - exp(-k * dist)) / k;
}

/**
 * The sun's own light scattered once toward the eye, between distances t0 and t1 along the ray, as if nothing shaded
 * the water (the same closed form). The volumetric pass does this integral properly, with the shadow maps, as far as
 * it marches; this is for beyond, and for what surfaces mirror.
 */
vec3 directInscatter(vec3 ro, vec3 rd, float t0, float t1) {
	vec3 k = max(EXTINCTION - DOWNWELLING * rd.y / max(G.sun.y, 0.3), vec3(0.004));
	return SCATTER * waterPhase(dot(rd, G.sun.xyz)) * sunAt(ro.y) * (exp(-k * t0) - exp(-k * t1)) / k;
}

/** All the light the water sends along a ray, unshadowed: what a mirror in the water shows. */
vec3 inscatter(vec3 ro, vec3 rd, float dist) {
	return ambientInscatter(ro, rd, dist) + directInscatter(ro, rd, 0.0, dist);
}

vec3 transmittance(float dist) {
	return exp(-EXTINCTION * dist);
}

/**
 * What the eye sees of `color` at `position`: dimmed by the water between, plus the water's diffuse glow. (The sun's
 * beams in that water are added afterwards by the volumetric pass, which knows where they are shaded.)
 */
vec3 throughWater(vec3 color, vec3 position) {
	vec3 rd = position - G.camera.xyz;
	float dist = length(rd);
	rd /= dist;
	return color * transmittance(dist) + ambientInscatter(G.camera.xyz, rd, dist);
}

/** Distance along the view axis of a depth-buffer value. */
float viewDepth(float d) {
	return G.planes.x * G.planes.y / (G.planes.y - d * (G.planes.y - G.planes.x));
}

// -- small tools --------------------------------------------------------------------------------------------------------

float hash11(float p) {
	p = fract(p * 0.1031);
	p *= p + 33.33;
	return fract(p * (p + p));
}

vec3 hash31(float p) {
	vec3 p3 = fract(vec3(p) * vec3(0.1031, 0.1030, 0.0973));
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.xxy + p3.yzz) * p3.zyx);
}

float hash12(vec2 p) {
	vec3 p3 = fract(vec3(p.xyx) * 0.1031);
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.x + p3.y) * p3.z);
}

/** Interleaved gradient noise: a dither that is different in every pixel and every frame. */
float dither(vec2 pixel) {
	return fract(52.9829189 * fract(dot(pixel + 5.588238 * mod(G.lens.w, 64.0), vec2(0.06711056, 0.00583715))));
}

vec3 rotate(vec4 q, vec3 v) {
	return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

/** How far the swell has pushed the water at time t (m): a long wave and a shorter one, along one axis. */
vec2 swell(float t) {
	return vec2(0.86, 0.5) * (0.13 * sin(t * 0.75) + 0.06 * sin(t * 1.31 + 1.0));
}

/** Where the caustic pattern (a tiling texture) falls on a point: along the sun's rays, from the surface. */
vec2 causticUv(vec3 p) {
	return (p.xz - G.sun.xz * (p.y / max(G.sun.y, 0.3))) * (1.0 / 3.8);
}

/** The corners of a quad drawn as two triangles (gl_VertexIndex 0..5). */
const vec2 QUAD[6] = vec2[](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(-1.0, 1.0), vec2(1.0, -1.0), vec2(1.0, 1.0));
