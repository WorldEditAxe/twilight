// What every shader of the street knows: the frame's globals (one uniform buffer, set 0) and a few small functions.

layout(set = 0, binding = 0, std140) uniform Globals {
	mat4 viewProj;       // world to clip, with this frame's sub-pixel jitter
	mat4 invViewProj;
	mat4 prevViewProj;   // last frame's, without jitter: where a point was on screen
	mat4 view;
	mat4 reflViewProj;   // the camera mirrored in the wet ground (y = 0)
	vec4 camPos;         // xyz, w: time in seconds
	vec4 screen;         // the scene image: width, height, 1/width, 1/height
	vec4 outSize;        // the resolved picture: the same four
	vec4 jitter;         // xy: jitter in UV, z: frame number, w: 1 when the history is valid
	vec4 params;         // x: wetness, y: rain, z: exposure, w: debug view
	vec4 gridMin;        // light grid: origin, w: cell size
	vec4 gridDim;        // cells in x, y, z
	vec4 fogMin;         // fog volume: origin, w: density (1/m)
	vec4 fogInvSize;     // 1 / extent
	vec4 fogAmbient;     // the city's glow where the volume ends, w: unused
	vec4 quality;        // x: reflection steps, y: fog steps, z: ambient occlusion on, w: splashes among the rain
	vec4 camDir;         // forward, w: tan(fov / 2)
	vec4 camRight;       // right, w: aspect
	vec4 camUp;
	vec4 clipInfo;       // near
	vec4 movers[12];     // things that move as a whole: xyz offset, w: yaw
	vec4 dynPos[4];      // moving spot lights: xyz, w: range
	vec4 dynColor[4];    // rgb, w: cosine of the cone's half angle
	vec4 dynDir[4];
	vec4 dayAmbient;     // rgb: the sky's light on surfaces (nothing at night), w: how bright signs and lamps burn
	vec4 sunDir;         // towards the sun or the moon, w: daylight, 0 (night) to 1 (day)
	vec4 rooms[6];       // three interiors, each a box (min, max): no rain falls inside
	vec4 bursts[4];      // splashes kicked up by feet and falling things: xyz, w: when
	vec4 solids[48];     // the fittings on the shops' floors, boxes (min, w: 1 / max): their contact shadows
	vec4 inside[32];     // the sixteen nearest interiors, each a box: min (w: the ambient light it keeps for itself, -1 after
	                     // the last), max (w: the side its front is on: 0 -x, 1 +x, 2 -z, 3 +z)
	vec4 doors[96];      // the shops' sliding doors beyond the movers: xyz offset
	vec4 shadowOf[640];  // per lamp that casts shadows: where its map is in the shadow atlas (xy: corner, z: size, in UV;
	                     // z = 0: it has none now), w: the tangent of half the angle the map covers
} G;

const float PI = 3.14159265;

float saturate(float x) { return clamp(x, 0.0, 1.0); }
float sq(float x) { return x * x; }
float max3(vec3 v) { return max(v.x, max(v.y, v.z)); }
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

float hash11(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
float hash21(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
vec2 hash22(vec2 p) { vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
vec3 hash31(float p) { vec3 q = fract(vec3(p) * vec3(0.1031, 0.1030, 0.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xxy + q.yzz) * q.zyx); }

/** Interleaved gradient noise (Jimenez), moved every frame so that temporal anti-aliasing averages it away. */
float ign(vec2 pixel) {
	pixel += 5.588238 * mod(G.jitter.z, 64.0);
	return fract(52.9829189 * fract(dot(pixel, vec2(0.06711056, 0.00583715))));
}

/** The world position of a pixel of the scene image from its depth. */
vec3 worldAt(vec2 uv, float depth) {
	vec4 p = G.invViewProj * vec4(uv * 2.0 - 1.0, depth, 1.0);
	return p.xyz / p.w;
}
/** Distance along the view axis for a depth-buffer value. */
/** (depth is reversed and the far plane is at infinity: 1 at the near plane, 0 infinitely far; precision is even) */
float viewZ(float depth) { return G.clipInfo.x / max(depth, 1e-7); }
/** Which of the interiors near the camera p is inside, or -1 (no rain falls there, nothing is wet). */
int interiorAt(vec3 p) {
	for (int i = 0; i < 16; i++) {
		vec4 lo = G.inside[i * 2];
		if (lo.w < -0.5) break;
		if (all(greaterThan(p, lo.xyz)) && all(lessThan(p, G.inside[i * 2 + 1].xyz))) return i;
	}
	return -1;
}
bool indoors(vec3 p) { return interiorAt(p) >= 0; }
bool within(int i, vec3 p) { return i >= 0 && all(greaterThan(p, G.inside[i * 2].xyz)) && all(lessThan(p, G.inside[i * 2 + 1].xyz)); }
/** How far inside interior i the point p is from its front wall, metres. */
float fromFront(int i, vec3 p) {
	vec4 lo = G.inside[i * 2], hi = G.inside[i * 2 + 1];
	return hi.w < 0.5 ? p.x - lo.x : hi.w < 1.5 ? hi.x - p.x : hi.w < 2.5 ? p.z - lo.z : hi.z - p.z;
}
